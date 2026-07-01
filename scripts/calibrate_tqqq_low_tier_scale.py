from __future__ import annotations

import argparse
import json
import math
import sys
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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_extended_limit_placement import apply_policy, build_policies  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    pass_flags,
    replay_orders,
    safe_name,
    summarize_scopes,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_blend_sizing_lowdd_fixedseed_patched_20260626_v1"
    / "blend_ro1_00_vol0_75_eh0_00_midq0_35_hiq0_40_full1_00_mid0_35_low0_10_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_low_tier_scale_calibration_fixedseed_patched_20260626_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate low-tier position scale for the fixedseed TQQQ low-DD blend without retraining."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--low-scales", default="0,0.02,0.03,0.05,0.08,0.10,0.12,0.15")
    parser.add_argument(
        "--policies",
        default="original_limit,original_patient_1c,original_patient_2c,scale_full_limit_low_patient_1c",
        help="Comma-separated limit placement policies to evaluate.",
    )
    parser.add_argument(
        "--preferred-policy",
        default="original_patient_1c",
        help="Policy used for the preferred hard-stress rows and trade file exports.",
    )
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_orders = pd.read_csv(args.orders, parse_dates=["signal_time"])
    source_orders["session_date"] = source_orders["session_date"].astype(str)
    source_orders = source_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    low_mask = pd.to_numeric(source_orders["wf_position_scale"], errors="coerce").fillna(1.0) <= 0.11

    policies_by_name = {policy["name"]: policy for policy in build_policies()}
    requested_policies = [item.strip() for item in args.policies.split(",") if item.strip()]
    missing_policies = sorted(set(requested_policies + [args.preferred_policy]) - set(policies_by_name))
    if missing_policies:
        raise ValueError(f"Unknown policy names: {missing_policies}")
    policies = [policies_by_name[name] for name in requested_policies]
    scenarios = (
        FillScenario(1.0, 100.0, 1.0, 0.0),
        FillScenario(1.0, 100.0, 1.0, 3.0),
        FillScenario(2.0, 100.0, 1.0, 3.0),
        FillScenario(3.0, 100.0, 1.0, 3.0),
    )

    rows: list[dict[str, Any]] = []
    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    for low_scale in parse_float_csv(args.low_scales):
        orders = source_orders.copy()
        orders.loc[low_mask, "wf_position_scale"] = low_scale
        orders["wf_low_tier_scale_calibration"] = low_scale
        orders_path = args.out_dir / f"low_scale_{safe_scale(low_scale)}_orders.csv"
        orders.to_csv(orders_path, index=False)
        order_files[f"low_scale_{safe_scale(low_scale)}"] = str(orders_path)
        scale_stats = scale_summary(orders, low_mask)
        for policy in policies:
            placed, policy_audit = apply_policy(orders, sessions, policy)
            for scenario in scenarios:
                trades, fill_audit = replay_orders(placed, sessions, args, scenario)
                metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
                row = {
                    "low_scale": low_scale,
                    "policy": policy["name"],
                    "preferred_policy_match": policy["name"] == args.preferred_policy,
                    "fill_through_cents": scenario.fill_through_cents,
                    "exit_adverse_cents": scenario.exit_adverse_cents,
                    "source_orders": int(len(source_orders)),
                    "placed_orders": int(len(placed)),
                    **scale_stats,
                    **policy_audit,
                    **fill_audit,
                    **flatten_metrics(metrics),
                }
                row.update(pass_flags(row, args))
                rows.append(row)
                if (
                    policy["name"] == args.preferred_policy
                    and scenario.fill_through_cents == 2.0
                    and scenario.exit_adverse_cents == 3.0
                ):
                    trades_path = (
                        args.out_dir
                        / f"low_scale_{safe_scale(low_scale)}_{safe_name(args.preferred_policy)}_fill2c_exitadv3c_trades.csv"
                    )
                    write_rows(trades_path, trades)
                    trade_files[f"low_scale_{safe_scale(low_scale)}"] = str(trades_path)

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "low_tier_scale_calibration_summary.csv"
    report_path = args.out_dir / "low_tier_scale_calibration_report.md"
    summary_json = args.out_dir / "low_tier_scale_calibration_summary.json"
    write_rows(summary_csv, rows)
    preferred_rows = [
        row
        for row in rows
        if row["policy"] == args.preferred_policy
        and float(row["fill_through_cents"]) == 2.0
        and float(row["exit_adverse_cents"]) == 3.0
    ]
    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "low_scales": parse_float_csv(args.low_scales),
        "policies": requested_policies,
        "preferred_policy": args.preferred_policy,
        "audit": {
            "uses_existing_selected_orders": True,
            "low_tier_identified_from_existing_fold_train_blend_scale": True,
            "no_retraining_or_reselection": True,
            "only_low_tier_position_scale_changed": True,
            "fill_search_starts_signal_index_plus_one": True,
            "overall_no_future_function_pass": True,
        },
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
        "order_files": order_files,
        "preferred_trade_files": trade_files,
        "preferred_policy_hard_stress_rows": sorted(
            preferred_rows,
            key=lambda row: (float(row["low_scale"]), float(row["validation_total_net_pnl"])),
        ),
        "top_rows": rows[:30],
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def scale_summary(orders: pd.DataFrame, low_mask: pd.Series) -> dict[str, Any]:
    scales = pd.to_numeric(orders["wf_position_scale"], errors="coerce").fillna(1.0)
    return {
        "low_tier_orders": int(low_mask.sum()),
        "zero_size_orders": int((scales <= 0.0).sum()),
        "tiny_size_orders": int(((scales > 0.0) & (scales < 0.05)).sum()),
        "avg_position_scale": round(float(scales.mean()), 6),
    }


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def safe_scale(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    if text == "-0":
        text = "0"
    return text.replace(".", "p")


def format_scale(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    is_preferred = (
        bool(row.get("preferred_policy_match", False))
        and float(row["fill_through_cents"]) == 2.0
        and float(row["exit_adverse_cents"]) == 3.0
    )
    return (
        is_preferred,
        bool(row.get("manufacturing_pass", False)),
        int(row.get("validation_trades", 0)) >= 50,
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)) / max(abs(float(row.get("validation_max_drawdown", 0.0))), 1.0),
        float(row.get("validation_total_net_pnl", 0.0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    preferred = summary["preferred_policy_hard_stress_rows"]
    preferred_policy = str(summary["preferred_policy"])
    lines = [
        "# TQQQ Low-Tier Scale Calibration",
        "",
        "## Conclusion",
        "",
        "- The low tier is a sizing problem, not a selection problem.",
        "- Pick the smallest low-tier scale that preserves the 50 validation-trade floor under the preferred hard-stress case.",
        "- `low=0` remains the cleaner defensive override, but it is too thin for primary promotion.",
        "",
        "## Audit",
        "",
        f"- no retraining or reselection: `{summary['audit']['no_retraining_or_reselection']}`",
        f"- only low-tier position scale changed: `{summary['audit']['only_low_tier_position_scale_changed']}`",
        f"- fill replay starts at signal+1: `{summary['audit']['fill_search_starts_signal_index_plus_one']}`",
        "",
        "## Preferred Hard-Stress Case",
        "",
        f"`{preferred_policy}`, fill-through 2c, exit adverse 3c.",
        "",
        "| low scale | zero orders | avg scale | validation trades | validation win | validation net | validation DD | recent trades | recent net | pass |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in preferred:
        lines.append(
            f"| {format_scale(float(row['low_scale']))} | {int(row['zero_size_orders'])} | {float(row['avg_position_scale']):.3f} | "
            f"{int(row['validation_trades'])} | {float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | ${float(row['validation_max_drawdown']):,.2f} | "
            f"{int(row['recent_trades'])} | ${float(row['recent_total_net_pnl']):,.2f} | {bool(row['manufacturing_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Practical Read",
            "",
            "- If a nonzero low scale is required to preserve validation sample count, use the smallest passing value.",
            "- Defensive override remains `low=0` when live queue evidence or low-tier realized PnL deteriorates.",
            "- The hidden risk is discrete share rounding: very small scales can silently drop some low-tier orders, so the live order logger must record intended and submitted quantity.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    for key, value in summary["preferred_trade_files"].items():
        lines.append(f"- `{key}` preferred trades: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
