from __future__ import annotations

import argparse
import json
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
    parse_float_csv,
    pass_flags,
    replay_orders,
    safe_name,
    summarize_scopes,
)


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_yfinance_gap_patch_20260626_v1"
    / "tqqq_1m_polygon_yfinance_patch.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_low_tier_scale_calibration_hybrid_v1"
    / "low_scale_0p01_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low001_hybrid_queue_sensitivity_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stress the current TQQQ UVXY-pre60 hybrid policy under stricter queue/fill assumptions."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--policy", default="scale_full_limit_low_patient_1c")
    parser.add_argument("--low-scale", type=float, default=0.01)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", default="1,2,3,4,5")
    parser.add_argument("--exit-adverse-cents", default="0,1,2,3,5")
    parser.add_argument("--entry-participation-pcts", default="100,2,1,0.5,0.25,0.1")
    parser.add_argument("--min-fill-fractions", default="1.0,0.5")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-key-trade-files", action="store_true", default=True)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw_orders = pd.read_csv(args.orders, parse_dates=["signal_time"])
    raw_orders["session_date"] = raw_orders["session_date"].astype(str)
    raw_orders = raw_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)

    policy = find_policy(args.policy)
    placed, policy_audit = apply_policy(raw_orders, sessions, policy)
    placed_path = args.out_dir / "placed_orders.csv"
    placed.to_csv(placed_path, index=False)

    scenarios = [
        FillScenario(fill, participation, min_fill, exit_adv)
        for fill in parse_float_csv(args.fill_through_cents)
        for participation in parse_float_csv(args.entry_participation_pcts)
        for min_fill in parse_float_csv(args.min_fill_fractions)
        for exit_adv in parse_float_csv(args.exit_adverse_cents)
    ]
    rows: list[dict[str, Any]] = []
    trade_files: dict[str, str] = {}
    for scenario in scenarios:
        trades, fill_audit = replay_orders(placed, sessions, args, scenario)
        metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
        row = {
            "policy": policy["name"],
            "scenario_key": scenario.key,
            "fill_through_cents": scenario.fill_through_cents,
            "entry_participation_pct": scenario.entry_participation_pct,
            "min_fill_fraction": scenario.min_fill_fraction,
            "exit_adverse_cents": scenario.exit_adverse_cents,
            "source_orders": int(len(raw_orders)),
            "placed_orders": int(len(placed)),
            **policy_audit,
            **fill_audit,
            **flatten_metrics(metrics),
        }
        row.update(pass_flags(row, args))
        rows.append(row)
        if args.write_key_trade_files and is_key_scenario(scenario):
            trades_path = args.out_dir / f"{safe_name(scenario.key)}_trades.csv"
            write_rows(trades_path, trades)
            trade_files[scenario.key] = str(trades_path)

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "queue_sensitivity_summary.csv"
    summary_json = args.out_dir / "queue_sensitivity_summary.json"
    report_path = args.out_dir / "queue_sensitivity_report.md"
    write_rows(summary_csv, rows)
    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "policy": policy["name"],
        "placed_orders": str(placed_path),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "rows": len(rows),
        "low_scale": float(args.low_scale),
        "audit": {
            "applies_current_policy_before_stress": True,
            "uses_current_calibrated_low_tier_orders": True,
            "uses_selected_orders_without_retraining": True,
            "fill_search_starts_signal_index_plus_one": True,
            "entry_participation_caps_fill_bar_volume": True,
            "daily_stop_applied_to_replayed_pnl": True,
            "no_future_function_added": True,
        },
        "current_reference": current_reference(rows),
        "deterministic_fill_depth_rows": deterministic_fill_depth_rows(rows),
        "exit_adverse_rows": exit_adverse_rows(rows),
        "participation_frontier_rows": participation_frontier_rows(rows),
        "top_rows": rows[:30],
        "trade_files": trade_files,
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
            "placed_orders": str(placed_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def find_policy(name: str) -> dict[str, Any]:
    for policy in build_policies():
        if policy["name"] == name:
            return policy
    raise ValueError(f"Policy not found: {name}")


def is_key_scenario(scenario: FillScenario) -> bool:
    if float(scenario.entry_participation_pct) != 100.0 or float(scenario.min_fill_fraction) != 1.0:
        return False
    if float(scenario.exit_adverse_cents) == 3.0 and float(scenario.fill_through_cents) in {1.0, 2.0, 3.0, 4.0, 5.0}:
        return True
    return float(scenario.fill_through_cents) == 2.0 and float(scenario.exit_adverse_cents) in {0.0, 1.0, 2.0, 3.0, 5.0}


def current_reference(rows: list[dict[str, Any]]) -> dict[str, Any]:
    found = find_rows(rows, fill=2.0, participation=100.0, min_fill=1.0, exit_adv=3.0)
    return compact_row(found[0]) if found else {}


def deterministic_fill_depth_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found = [
        row for row in rows
        if float(row["entry_participation_pct"]) == 100.0
        and float(row["min_fill_fraction"]) == 1.0
        and float(row["exit_adverse_cents"]) == 3.0
    ]
    return [compact_row(row) for row in sorted(found, key=lambda item: float(item["fill_through_cents"]))]


def exit_adverse_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found = [
        row for row in rows
        if float(row["fill_through_cents"]) == 2.0
        and float(row["entry_participation_pct"]) == 100.0
        and float(row["min_fill_fraction"]) == 1.0
    ]
    return [compact_row(row) for row in sorted(found, key=lambda item: float(item["exit_adverse_cents"]))]


def participation_frontier_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found = [
        row for row in rows
        if float(row["fill_through_cents"]) == 2.0
        and float(row["exit_adverse_cents"]) == 3.0
        and float(row["min_fill_fraction"]) == 1.0
    ]
    return [compact_row(row) for row in sorted(found, key=lambda item: -float(item["entry_participation_pct"]))]


def find_rows(
    rows: list[dict[str, Any]],
    *,
    fill: float,
    participation: float,
    min_fill: float,
    exit_adv: float,
) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if float(row["fill_through_cents"]) == fill
        and float(row["entry_participation_pct"]) == participation
        and float(row["min_fill_fraction"]) == min_fill
        and float(row["exit_adverse_cents"]) == exit_adv
    ]


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario_key": str(row["scenario_key"]),
        "fill_through_cents": float(row["fill_through_cents"]),
        "entry_participation_pct": float(row["entry_participation_pct"]),
        "min_fill_fraction": float(row["min_fill_fraction"]),
        "exit_adverse_cents": float(row["exit_adverse_cents"]),
        "filled_orders": int(row["filled_orders"]),
        "missed_no_touch_orders": int(row["missed_no_touch_orders"]),
        "skipped_liquidity_orders": int(row["skipped_liquidity_orders"]),
        "partial_fill_orders": int(row["partial_fill_orders"]),
        "validation_trades": int(row["validation_trades"]),
        "validation_win_rate": float(row["validation_win_rate"]),
        "validation_total_net_pnl": float(row["validation_total_net_pnl"]),
        "validation_max_drawdown": float(row["validation_max_drawdown"]),
        "validation_worst_day": float(row["validation_worst_day"]),
        "recent_trades": int(row["recent_trades"]),
        "recent_win_rate": float(row["recent_win_rate"]),
        "recent_total_net_pnl": float(row["recent_total_net_pnl"]),
        "manufacturing_pass": bool(row["manufacturing_pass"]),
    }


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_net = float(row.get("validation_total_net_pnl", 0.0))
    validation_dd = abs(float(row.get("validation_max_drawdown", 0.0)))
    current_style = (
        float(row["fill_through_cents"]) == 2.0
        and float(row["entry_participation_pct"]) == 100.0
        and float(row["min_fill_fraction"]) == 1.0
        and float(row["exit_adverse_cents"]) == 3.0
    )
    return (
        bool(row.get("manufacturing_pass", False)),
        current_style,
        int(row.get("validation_trades", 0)) >= 50,
        float(row.get("validation_win_rate", 0.0)),
        validation_net / max(validation_dd, 1.0),
        validation_net,
        float(row.get("recent_total_net_pnl", 0.0)),
        -float(row.get("fill_through_cents", 0.0)),
        -float(row.get("exit_adverse_cents", 0.0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    reference = summary["current_reference"]
    low_scale_text = format_scale(summary.get("low_scale", 0.01))
    lines = [
        f"# TQQQ UVXY Pre60 Low-{low_scale_text} Hybrid Queue Sensitivity",
        "",
        "## Conclusion",
        "",
        "- This is a manufacturing-cost stress test for the current paper-primary strategy, not a new signal search.",
        "- The replay applies `scale_full_limit_low_patient_1c` first, then varies entry trade-through depth, exit adverse pricing, and fill-bar volume participation.",
        "- The practical question is the break point: how much queue and exit degradation can the current edge absorb before the 60% validation gate fails.",
        "",
        "## Current Reference",
        "",
    ]
    if reference:
        lines.extend(
            [
                f"- scenario: `{reference['scenario_key']}`",
                f"- validation: {reference['validation_trades']} trades, {reference['validation_win_rate']:.1%} win, ${reference['validation_total_net_pnl']:,.2f} net",
                f"- recent: {reference['recent_trades']} trades, {reference['recent_win_rate']:.1%} win, ${reference['recent_total_net_pnl']:,.2f} net",
                f"- pass: `{reference['manufacturing_pass']}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Fill-Through Break Point",
            "",
            "| fill-through | filled | validation trades | validation win | validation net | validation DD | recent net | pass |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["deterministic_fill_depth_rows"]:
        lines.append(row_line(row, "fill_through_cents", "c"))
    lines.extend(
        [
            "",
            "## Exit Adverse Sensitivity",
            "",
            "| exit adverse | filled | validation trades | validation win | validation net | validation DD | recent net | pass |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["exit_adverse_rows"]:
        lines.append(row_line(row, "exit_adverse_cents", "c"))
    lines.extend(
        [
            "",
            "## Participation Frontier",
            "",
            "| max fill-bar participation | filled | validation trades | validation win | validation net | validation DD | recent net | liquidity skips | pass |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["participation_frontier_rows"]:
        lines.append(
            f"| {row['entry_participation_pct']:.2f}% | {row['filled_orders']} | {row['validation_trades']} | "
            f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['validation_max_drawdown']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"{row['skipped_liquidity_orders']} | {row['manufacturing_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- current policy applied before stress: `{summary['audit']['applies_current_policy_before_stress']}`",
            f"- current low={low_scale_text} orders used: `{summary['audit']['uses_current_calibrated_low_tier_orders']}`",
            f"- no retraining or reselection: `{summary['audit']['uses_selected_orders_without_retraining']}`",
            f"- no future function added: `{summary['audit']['no_future_function_added']}`",
            f"- rows tested: `{summary['rows']}`",
            "",
            "## Files",
            "",
            f"- placed orders: `{summary['outputs']['placed_orders']}`",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
            f"- report: `{summary['outputs']['report']}`",
        ]
    )
    if summary["trade_files"]:
        lines.extend(["", "## Key Trade Files", ""])
        for key, value in summary["trade_files"].items():
            lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def row_line(row: dict[str, Any], key: str, suffix: str) -> str:
    return (
        f"| {row[key]:.0f}{suffix} | {row['filled_orders']} | {row['validation_trades']} | "
        f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
        f"${row['validation_max_drawdown']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
        f"{row['manufacturing_pass']} |"
    )


def format_scale(value: Any) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


if __name__ == "__main__":
    raise SystemExit(main())
