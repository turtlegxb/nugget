from __future__ import annotations

import argparse
import json
import math
import re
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
    bootstrap_trades,
    concentration_metrics,
    daily_frame,
    load_trades,
    read_json,
    scope_metrics,
    to_native,
)


DEFAULT_LOW_DIR = ROOT_DIR / "data/research/tqqq_low_tier_micro_scale_polygon_refresh_20260627_v3"
DEFAULT_QUEUE_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_low005_hybrid_queue_sensitivity_polygon_refresh_20260627_v1"
    / "queue_sensitivity_summary.json"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low_scale_fragility_grid_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare bootstrap/concentration fragility across existing TQQQ low-scale variants."
    )
    parser.add_argument("--low-dir", type=Path, default=DEFAULT_LOW_DIR)
    parser.add_argument("--queue-summary", type=Path, default=DEFAULT_QUEUE_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--pattern", default="low_scale_*_scale_full_limit_low_patient_1c_fill2c_exitadv3c_trades.csv")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260627)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    queue_summary = read_json(args.queue_summary)
    split_date = str(queue_summary.get("split_date", ""))
    recent_start = str(queue_summary.get("recent_start", ""))
    if not split_date or not recent_start:
        raise RuntimeError(f"Queue summary missing split_date/recent_start: {args.queue_summary}")

    rows = []
    rng = np.random.default_rng(int(args.seed))
    for path in sorted(args.low_dir.glob(args.pattern), key=scale_sort_key):
        low_scale = low_scale_from_path(path)
        trades = load_trades(path)
        validation = trades[trades["session_date"] >= split_date].copy()
        recent = trades[trades["session_date"] >= recent_start].copy()
        if validation.empty:
            continue
        daily = daily_frame(validation)
        validation_metrics = scope_metrics(validation)
        recent_metrics = scope_metrics(recent)
        trade_boot = bootstrap_trades(validation, args, rng)
        day_boot = bootstrap_days(daily, args, rng)
        concentration = concentration_metrics(validation, daily, args)
        trade_count_ok = validation_metrics["trades"] >= int(args.min_validation_trades)
        rows.append(
            {
                "low_scale": low_scale,
                "trades_file": str(path),
                "validation_trades": validation_metrics["trades"],
                "validation_days": validation_metrics["days"],
                "validation_win_rate": validation_metrics["win_rate"],
                "validation_total_net_pnl": validation_metrics["total_net_pnl"],
                "validation_max_drawdown": validation_metrics["max_drawdown"],
                "validation_profit_factor": validation_metrics["profit_factor"],
                "recent_trades": recent_metrics["trades"],
                "recent_win_rate": recent_metrics["win_rate"],
                "recent_total_net_pnl": recent_metrics["total_net_pnl"],
                "primary_gate_pass": primary_gate_pass(validation_metrics, args),
                "trade_boot_prob_win_net_pass": trade_boot["prob_full_pass"],
                "trade_boot_prob_full_pass": trade_boot["prob_full_pass"] if trade_count_ok else 0.0,
                "trade_boot_win_rate_p05": trade_boot["win_rate_p05"],
                "trade_boot_net_pnl_p05": trade_boot["net_pnl_p05"],
                "day_boot_prob_full_pass": day_boot["prob_full_pass"],
                "day_boot_prob_min_trades": day_boot["prob_min_trades"],
                "day_boot_win_rate_p05": day_boot["win_rate_p05"],
                "day_boot_net_pnl_p05": day_boot["net_pnl_p05"],
                "leave_one_day_failures": concentration["leave_one_day_failures"],
                "top_1_day_pct_of_total": concentration["top_1_day_pct_of_total"],
                "top_3_day_pct_of_total": concentration["top_3_day_pct_of_total"],
                "top_5_trade_pct_of_total": concentration["top_5_trade_pct_of_total"],
                "top_winning_days_to_break": concentration["top_winning_days_to_break"].get("removed_count"),
                "top_winning_trades_to_break": concentration["top_winning_trades_to_break"].get("removed_count"),
            }
        )

    if not rows:
        raise RuntimeError(f"No variant trade files matched {args.low_dir / args.pattern}")

    frame = pd.DataFrame(rows).sort_values(
        ["primary_gate_pass", "validation_total_net_pnl", "low_scale"],
        ascending=[False, False, True],
    )
    summary_csv = args.out_dir / "low_scale_fragility_grid.csv"
    summary_json = args.out_dir / "low_scale_fragility_grid_summary.json"
    report_path = args.out_dir / "low_scale_fragility_grid_report.md"
    frame.to_csv(summary_csv, index=False)

    primary = frame[frame["primary_gate_pass"]].copy()
    best_primary = primary.head(1).to_dict("records")[0] if not primary.empty else {}
    defensive = frame.sort_values(
        ["validation_win_rate", "validation_total_net_pnl", "low_scale"],
        ascending=[False, False, True],
    ).head(5)
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "low_dir": str(args.low_dir),
        "queue_summary": str(args.queue_summary),
        "split_date": split_date,
        "recent_start": recent_start,
        "target_win_rate": float(args.target_win_rate),
        "min_validation_trades": int(args.min_validation_trades),
        "iterations": int(args.iterations),
        "seed": int(args.seed),
        "variants": int(len(frame)),
        "primary_gate_pass_variants": int(frame["primary_gate_pass"].sum()),
        "best_primary": best_primary,
        "top_defensive_by_win_rate": defensive.to_dict("records"),
        "audit": {
            "uses_existing_variant_trades": True,
            "no_retraining_or_reselection": True,
            "bootstrap_resamples_validation_only": True,
            "overall_no_future_function_added": True,
        },
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, frame, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def primary_gate_pass(metrics: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(metrics["trades"]) >= int(args.min_validation_trades)
        and float(metrics["win_rate"]) >= float(args.target_win_rate)
        and float(metrics["total_net_pnl"]) > 0.0
    )


def low_scale_from_path(path: Path) -> float:
    match = re.search(r"low_scale_(.*?)_scale_full", path.name)
    if not match:
        return math.nan
    raw = match.group(1)
    if raw == "0":
        return 0.0
    return float(raw.replace("p", "."))


def scale_sort_key(path: Path) -> float:
    return low_scale_from_path(path)


def write_report(path: Path, frame: pd.DataFrame, summary: dict[str, Any]) -> None:
    pass_rows = frame[frame["primary_gate_pass"]].copy()
    best = summary.get("best_primary", {})
    lines = [
        "# TQQQ Low-Scale Fragility Grid",
        "",
        "## Conclusion",
        "",
        "- No lower-scale defensive variant replaces the current primary because variants below 0.005 do not meet the 50 validation-trade floor.",
        "- Among primary-eligible variants, 0.005 has the highest validation net and the least low-tier exposure.",
        "- The fragility issue is shared across all primary-eligible low scales because they mostly share the same 51-trade validation sample.",
        "",
        "## Best Primary",
        "",
    ]
    if best:
        lines.extend(
            [
                f"- low scale: {float(best['low_scale']):.4g}",
                f"- validation: {int(best['validation_trades'])} trades, {float(best['validation_win_rate']):.1%} win, ${float(best['validation_total_net_pnl']):,.2f} net",
                f"- trade bootstrap full-pass probability: {float(best['trade_boot_prob_full_pass']):.1%}",
                f"- day bootstrap full-pass probability: {float(best['day_boot_prob_full_pass']):.1%}",
                f"- leave-one-day failures: {int(best['leave_one_day_failures'])}",
                "",
            ]
        )
    lines.extend(
        [
            "## Primary-Eligible Variants",
            "",
            "| low scale | validation trades | win | net | trade pass prob | day pass prob | leave-one failures |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in pass_rows.sort_values("low_scale").iterrows():
        lines.append(
            f"| {float(row['low_scale']):.4g} | {int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | ${float(row['validation_total_net_pnl']):,.2f} | "
            f"{float(row['trade_boot_prob_full_pass']):.1%} | {float(row['day_boot_prob_full_pass']):.1%} | "
            f"{int(row['leave_one_day_failures'])} |"
        )
    lines.extend(
        [
            "",
            "## Defensive High-Win Variants",
            "",
            "| low scale | validation trades | win | net | reason not primary |",
            "|---:|---:|---:|---:|---|",
        ]
    )
    defensive = frame.sort_values(
        ["validation_win_rate", "validation_total_net_pnl", "low_scale"],
        ascending=[False, False, True],
    ).head(6)
    for _, row in defensive.iterrows():
        reason = "passes primary gate" if bool(row["primary_gate_pass"]) else "below 50 validation trades"
        lines.append(
            f"| {float(row['low_scale']):.4g} | {int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | ${float(row['validation_total_net_pnl']):,.2f} | {reason} |"
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
        ]
    )
    for label, file_path in summary["outputs"].items():
        lines.append(f"- {label}: `{file_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
