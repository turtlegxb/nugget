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
DEFAULT_BASELINE_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "baseline_low02_no_extra_gate_orders.csv"
)
DEFAULT_GATE_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "uvxy_path_pre60_close_pos_ge_pastq0_35_failto0_02_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_open_path_gate_manufacturing_stress_patched_20260626_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stress baseline low=0.02 and UVXY pre60 gate orders after patient1c limit placement."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--baseline-orders", type=Path, default=DEFAULT_BASELINE_ORDERS)
    parser.add_argument("--gate-orders", type=Path, default=DEFAULT_GATE_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--baseline-label", default="baseline_low02")
    parser.add_argument("--gate-label", default="uvxy_pre60_closepos_gate")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", default="1,2,3,5")
    parser.add_argument("--entry-participation-pcts", default="100,5,2,1,0.5")
    parser.add_argument("--min-fill-fractions", default="1.0,0.5")
    parser.add_argument("--exit-adverse-cents", default="0,3")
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

    policy = find_policy("original_patient_1c")
    variants = {
        args.baseline_label: args.baseline_orders,
        args.gate_label: args.gate_orders,
    }
    scenarios = [
        FillScenario(fill, participation, min_fill, exit_adv)
        for fill in parse_float_csv(args.fill_through_cents)
        for participation in parse_float_csv(args.entry_participation_pcts)
        for min_fill in parse_float_csv(args.min_fill_fractions)
        for exit_adv in parse_float_csv(args.exit_adverse_cents)
    ]

    rows: list[dict[str, Any]] = []
    trade_files: dict[str, str] = {}
    placed_files: dict[str, str] = {}
    for variant, orders_path in variants.items():
        raw_orders = pd.read_csv(orders_path, parse_dates=["signal_time"])
        raw_orders["session_date"] = raw_orders["session_date"].astype(str)
        raw_orders = raw_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
        placed, policy_audit = apply_policy(raw_orders, sessions, policy)
        placed_path = args.out_dir / f"{variant}_patient1c_placed_orders.csv"
        placed.to_csv(placed_path, index=False)
        placed_files[variant] = str(placed_path)
        for scenario in scenarios:
            trades, fill_audit = replay_orders(placed, sessions, args, scenario)
            metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
            row = {
                "variant": variant,
                "orders": str(orders_path),
                "placed_orders_file": str(placed_path),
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
                trades_path = args.out_dir / f"{variant}_{safe_name(scenario.key)}_trades.csv"
                write_rows(trades_path, trades)
                trade_files[f"{variant}|{scenario.key}"] = str(trades_path)

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "open_path_gate_manufacturing_stress_summary.csv"
    summary_json = args.out_dir / "open_path_gate_manufacturing_stress_summary.json"
    report_path = args.out_dir / "open_path_gate_manufacturing_stress_report.md"
    write_rows(summary_csv, rows)
    summary = {
        "data": str(args.data),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "policy": policy["name"],
        "variants": {name: str(path) for name, path in variants.items()},
        "placed_order_files": placed_files,
        "scenarios": len(scenarios),
        "rows": len(rows),
        "audit": {
            "applies_patient1c_before_fill_stress": True,
            "uses_selected_orders_without_retraining": True,
            "uvxy_gate_thresholds_copied_from_prior_causal_scan": True,
            "fill_search_starts_signal_index_plus_one": True,
            "partial_fill_uses_fill_bar_volume_cap": True,
            "daily_stop_applied_to_replayed_pnl": True,
            "no_future_function_added": True,
        },
        "key_rows": key_rows(rows),
        "top_rows": rows[:30],
        "trade_files": trade_files,
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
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
    return (
        scenario.entry_participation_pct == 100.0
        and scenario.min_fill_fraction == 1.0
        and scenario.exit_adverse_cents == 3.0
        and scenario.fill_through_cents in {2.0, 3.0, 5.0}
    )


def key_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wanted = []
    for row in rows:
        if float(row["entry_participation_pct"]) != 100.0:
            continue
        if float(row["min_fill_fraction"]) != 1.0:
            continue
        if float(row["exit_adverse_cents"]) != 3.0:
            continue
        if float(row["fill_through_cents"]) not in {1.0, 2.0, 3.0, 5.0}:
            continue
        wanted.append(row)
    return sorted(wanted, key=lambda item: (str(item["variant"]), float(item["fill_through_cents"])))


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_dd = abs(float(row.get("validation_max_drawdown", 0.0)))
    return (
        bool(row.get("manufacturing_pass", False)),
        float(row.get("entry_participation_pct", 0.0)) >= 100.0,
        float(row.get("min_fill_fraction", 0.0)) >= 1.0,
        float(row.get("fill_through_cents", 0.0)) <= 2.0,
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)) / max(validation_dd, 1.0),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Open-Path Gate Manufacturing Stress",
        "",
        "## Conclusion",
        "",
        "- This compares `baseline_low02` versus the UVXY pre60 close-position sizing gate after applying `original_patient_1c` limit placement.",
        "- The key manufacturing question is whether the gate still helps when entry requires deeper trade-through or when fill-bar participation is capped.",
        "- Treat participation-cap rows as liquidity stress, not a prediction of live fill size.",
        "",
        "## Key Rows",
        "",
        "| variant | fill-through | participation | min fill | exit adverse | validation trades | validation win | validation net | validation DD | recent net | filled | pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["key_rows"]:
        lines.append(
            f"| `{row['variant']}` | {float(row['fill_through_cents']):.0f}c | "
            f"{float(row['entry_participation_pct']):.2f}% | {float(row['min_fill_fraction']):.2f} | "
            f"{float(row['exit_adverse_cents']):.0f}c | {int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | ${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['validation_max_drawdown']):,.2f} | ${float(row['recent_total_net_pnl']):,.2f} | "
            f"{int(row['filled_orders'])} | {bool(row['manufacturing_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Top Passing Rows",
            "",
            "| variant | scenario | validation trades | validation win | validation net | validation DD | recent net | filled | pass |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["top_rows"][:20]:
        lines.append(
            f"| `{row['variant']}` | `{row['scenario_key']}` | {int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | ${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['validation_max_drawdown']):,.2f} | ${float(row['recent_total_net_pnl']):,.2f} | "
            f"{int(row['filled_orders'])} | {bool(row['manufacturing_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- patient1c applied before stress: `{summary['audit']['applies_patient1c_before_fill_stress']}`",
            f"- no retraining or reselection: `{summary['audit']['uses_selected_orders_without_retraining']}`",
            f"- no future function added: `{summary['audit']['no_future_function_added']}`",
            f"- rows tested: `{summary['rows']}`",
            "",
            "## Files",
            "",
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


if __name__ == "__main__":
    raise SystemExit(main())
