from __future__ import annotations

import argparse
import json
import math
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

from audit_tqqq_low_scale_economic_sample import (  # noqa: E402
    economic_metrics,
    economic_primary_gate,
    load_trades,
    raw_primary_gate,
    scope_frames,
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
DEFAULT_OUT_DIR = (
    ROOT_DIR / "data/research/tqqq_fastres_action_policy_beta_resid_q027_economic_sample_audit_20260628_v1"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generic economic sample audit for a TQQQ trade CSV.")
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--stress-summary", type=Path, default=DEFAULT_STRESS_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--strategy-label", default="tqqq_fastres_action_policy_beta_resid_q027_hard_partial")
    parser.add_argument("--split-date", default="")
    parser.add_argument("--recent-start", default="")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--min-effective-trades", type=float, default=50.0)
    parser.add_argument("--min-full-tier-trades", type=int, default=50)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stress_summary = read_json(args.stress_summary) if args.stress_summary.exists() else {}
    split_date = args.split_date or str(stress_summary.get("split_date", ""))
    recent_start = args.recent_start or str(stress_summary.get("recent_start", ""))
    if not split_date or not recent_start:
        raise RuntimeError("split_date and recent_start must be supplied or present in --stress-summary.")

    trades = load_trades(args.trades)
    scope_rows: list[dict[str, Any]] = []
    tier_rows: list[dict[str, Any]] = []
    for scope, scoped in scope_frames(trades, split_date, recent_start):
        row = economic_metrics(scoped)
        row.update({"scope": scope, "strategy_label": args.strategy_label, "trades_file": str(args.trades)})
        row["raw_primary_gate_pass"] = raw_primary_gate(row, args) if scope == "validation" else False
        row["economic_primary_gate_pass"] = economic_primary_gate(row, args) if scope == "validation" else False
        row["minimum_effective_trades"] = min_effective(row)
        scope_rows.append(row)
        for tier, group in scoped.groupby("tier", sort=True):
            tier_row = economic_metrics(group)
            tier_row.update(
                {
                    "scope": scope,
                    "tier": str(tier),
                    "strategy_label": args.strategy_label,
                    "trades_file": str(args.trades),
                    "minimum_effective_trades": min_effective(tier_row),
                }
            )
            tier_rows.append(tier_row)

    scope_frame = pd.DataFrame(scope_rows)
    tier_frame = pd.DataFrame(tier_rows)
    validation = scope_frame[scope_frame["scope"].eq("validation")]
    validation_row = validation.iloc[0].to_dict() if not validation.empty else {}

    scope_csv = args.out_dir / "economic_sample_by_scope.csv"
    tier_csv = args.out_dir / "economic_sample_by_tier.csv"
    summary_json = args.out_dir / "economic_sample_audit_summary.json"
    report_path = args.out_dir / "economic_sample_audit_report.md"
    scope_frame.to_csv(scope_csv, index=False)
    tier_frame.to_csv(tier_csv, index=False)

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "strategy_label": args.strategy_label,
        "trades": str(args.trades),
        "stress_summary": str(args.stress_summary),
        "split_date": split_date,
        "recent_start": recent_start,
        "target_win_rate": float(args.target_win_rate),
        "min_validation_trades": int(args.min_validation_trades),
        "min_effective_trades": float(args.min_effective_trades),
        "min_full_tier_trades": int(args.min_full_tier_trades),
        "validation": validation_row,
        "audit": {
            "uses_existing_stress_trades": True,
            "no_retraining_or_reselection": True,
            "weights_use_realized_shares_notional_and_position_scale": True,
            "overall_no_future_function_added": True,
        },
        "outputs": {
            "scope_csv": str(scope_csv),
            "tier_csv": str(tier_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, scope_frame, tier_frame)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def min_effective(row: dict[str, Any]) -> float:
    keys = ("shares_effective_trades", "notional_effective_trades", "scale_effective_trades")
    values = [float(row.get(key, 0.0) or 0.0) for key in keys]
    return float(min(values)) if values else 0.0


def write_report(path: Path, summary: dict[str, Any], scope_frame: pd.DataFrame, tier_frame: pd.DataFrame) -> None:
    validation = summary.get("validation", {})
    validation_tiers = tier_frame[tier_frame["scope"].eq("validation")].copy()
    lines = [
        f"# {summary['strategy_label']} Economic Sample Audit",
        "",
        "## Conclusion",
        "",
        "- This audit checks whether raw trade count is backed by economically meaningful realized exposure.",
        "- It uses realized shares/notional from the supplied stressed trades and does not retrain or reselect anything.",
        "",
        "## Validation",
        "",
    ]
    if validation:
        lines.extend(
            [
                f"- raw validation trades: {int(validation['raw_trades'])}",
                f"- full-tier validation trades: {int(validation['full_tier_trades'])}",
                f"- raw win rate: {float(validation['raw_win_rate']):.1%}",
                f"- notional-weighted win rate: {float(validation['notional_weighted_win_rate']):.1%}",
                f"- total net PnL: ${float(validation['total_net_pnl']):,.2f}",
                f"- shares effective trades: {float(validation['shares_effective_trades']):.1f}",
                f"- notional effective trades: {float(validation['notional_effective_trades']):.1f}",
                f"- scale effective trades: {float(validation['scale_effective_trades']):.1f}",
                f"- minimum effective trades: {float(validation['minimum_effective_trades']):.1f}",
                f"- raw primary gate: {bool(validation['raw_primary_gate_pass'])}",
                f"- economic primary gate: {bool(validation['economic_primary_gate_pass'])}",
                "",
            ]
        )
    lines.extend(
        [
            "## Validation By Tier",
            "",
            "| tier | trades | raw win | net | notional pct | notional effective n |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    total_notional = float(validation.get("total_notional", 0.0) or 0.0)
    for _, row in validation_tiers.sort_values("tier").iterrows():
        lines.append(
            f"| `{row['tier']}` | {int(row['raw_trades'])} | {float(row['raw_win_rate']):.1%} | "
            f"${float(row['total_net_pnl']):,.2f} | {pct_of_total(row['total_notional'], total_notional):.1%} | "
            f"{float(row['notional_effective_trades']):.1f} |"
        )
    lines.extend(
        [
            "",
            "## Scope Grid",
            "",
            "| scope | raw trades | full trades | raw win | notional win | net | min effective n |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in scope_frame.sort_values("scope").iterrows():
        lines.append(
            f"| `{row['scope']}` | {int(row['raw_trades'])} | {int(row['full_tier_trades'])} | "
            f"{float(row['raw_win_rate']):.1%} | {float(row['notional_weighted_win_rate']):.1%} | "
            f"${float(row['total_net_pnl']):,.2f} | {float(row['minimum_effective_trades']):.1f} |"
        )
    lines.extend(["", "## Files", ""])
    for label, file_path in summary["outputs"].items():
        lines.append(f"- {label}: `{file_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pct_of_total(value: Any, total: float) -> float:
    if abs(float(total)) <= 1e-12:
        return 0.0
    return float(value) / float(total)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
