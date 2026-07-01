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
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    parse_float_csv,
    pass_flags,
    replay_orders,
    safe_name,
    summarize_scopes,
)
from walkforward_limit_path_selector import round_cent  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_ORDERS = (
    ROOT_DIR / "data/research/tqqq_extended_position_sizing_v1/pre60_risk_on_q0_40_low0_25_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_limit_placement_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay selected TQQQ orders with causal extended-hours limit-placement policies."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--strategy-label", default="")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", default="1,2,3")
    parser.add_argument("--exit-adverse-cents", default="0,3")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=8)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders, parse_dates=["signal_time"])
    orders["session_date"] = orders["session_date"].astype(str)
    orders = orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)

    policies = build_policies()
    scenarios = [
        FillScenario(fill, 100.0, 1.0, exit_adv)
        for fill in parse_float_csv(args.fill_through_cents)
        for exit_adv in parse_float_csv(args.exit_adverse_cents)
    ]

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    policy_audits: dict[str, dict[str, Any]] = {}
    for policy in policies:
        placed, policy_audit = apply_policy(orders, sessions, policy)
        policy_audits[policy["name"]] = policy_audit
        for scenario in scenarios:
            trades, fill_audit = replay_orders(placed, sessions, args, scenario)
            metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
            row = {
                "row_key": f"{policy['name']}|{scenario.key}",
                "policy": policy["name"],
                "description": policy["description"],
                "policy_mode": policy["mode"],
                "anchor": policy.get("anchor", ""),
                "offset_cents": policy.get("offset_cents", ""),
                "range_fraction": policy.get("range_fraction", ""),
                "fill_through_cents": scenario.fill_through_cents,
                "exit_adverse_cents": scenario.exit_adverse_cents,
                "source_orders": int(len(orders)),
                "placed_orders": int(len(placed)),
                **policy_audit,
                **fill_audit,
                **flatten_metrics(metrics),
            }
            row.update(pass_flags(row, args))
            rows.append(row)
            trades_by_key[row["row_key"]] = trades

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "limit_placement_summary.csv"
    summary_json = args.out_dir / "limit_placement_summary.json"
    report_path = args.out_dir / "limit_placement_report.md"
    write_rows(summary_csv, rows)

    policy_audit_csv = args.out_dir / "limit_placement_policy_audit.csv"
    write_rows(
        policy_audit_csv,
        [{"policy": name, **audit} for name, audit in sorted(policy_audits.items())],
    )

    trade_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = str(row["row_key"])
        path = args.out_dir / f"{safe_name(key)}_trades.csv"
        write_rows(path, trades_by_key[key])
        trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "strategy_label": args.strategy_label or args.orders.parent.name,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "policies": len(policies),
        "scenarios": len(scenarios),
        "rows": len(rows),
        "audit": {
            "selected_orders_only": True,
            "no_retraining_or_reselection": True,
            "policy_uses_order_row_or_signal_time_data_only": True,
            "fill_search_starts_signal_index_plus_one": True,
            "position_scale_preserved": True,
            "no_future_function_added": True,
        },
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "policy_audit_csv": str(policy_audit_csv),
            "report": str(report_path),
        },
        "top_rows": rows[:30],
        "baseline_rows": [
            row for row in rows if row["policy"] == "original_limit" and float(row["exit_adverse_cents"]) == 0.0
        ],
        "trade_files": trade_files,
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_policies() -> list[dict[str, Any]]:
    policies: list[dict[str, Any]] = [
        {
            "name": "signal_close",
            "description": "Place at the signal bar close.",
            "mode": "session_close",
        },
        {
            "name": "prev_1m_close",
            "description": "Place at the previous 1-minute close before the signal bar.",
            "mode": "prev_1m_close",
        },
        {
            "name": "original_limit",
            "description": "Use the selected strategy's original limit price.",
            "mode": "original_offset",
            "offset_cents": 0.0,
        },
    ]
    for cents in (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0):
        label = "patient" if cents > 0 else "aggressive"
        policies.append(
            {
                "name": f"original_{label}_{abs(cents):g}c",
                "description": f"Move original limit {abs(cents):g}c {label}.",
                "mode": "original_offset",
                "offset_cents": cents,
            }
        )

    for low_offset in (1.0, 2.0, 3.0):
        policies.append(
            {
                "name": f"scale_full_limit_low_patient_{low_offset:g}c",
                "description": (
                    "Use original limit for full-size orders and a more patient limit for low-size orders."
                ),
                "mode": "conditional_scale_offset",
                "scale_threshold": 0.5,
                "high_offset_cents": 0.0,
                "low_offset_cents": low_offset,
            }
        )
    for pass_offset, fail_offset in ((0.0, 1.0), (0.0, 2.0), (1.0, 2.0), (1.0, 3.0)):
        policies.append(
            {
                "name": f"gatepass_patient_{pass_offset:g}c_gatefail_patient_{fail_offset:g}c",
                "description": (
                    "Use the extended open-path gate state to make failed-gate orders more patient."
                ),
                "mode": "conditional_gate_offset",
                "pass_offset_cents": pass_offset,
                "fail_offset_cents": fail_offset,
            }
        )

    for anchor in ("tqqq_open_930", "tqqq_prev_rth_close", "tqqq_pre60_close", "tqqq_pre60_extreme", "tqqq_pre60_mid"):
        for cents in (0.0, 1.0, 2.0, 5.0):
            policies.append(
                {
                    "name": f"{anchor.replace('tqqq_', '')}_retest_{cents:g}c",
                    "description": f"Only make the original limit more patient toward {anchor} plus {cents:g}c.",
                    "mode": "anchor_retest",
                    "anchor": anchor,
                    "offset_cents": cents,
                }
            )

    for fraction in (0.10, 0.20, 0.35):
        policies.append(
            {
                "name": f"pre60_range_patient_{fraction:g}",
                "description": f"Move original limit more patient by {fraction:.0%} of pre60 range.",
                "mode": "range_patient_offset",
                "range_fraction": fraction,
            }
        )
    return policies


def apply_policy(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing_anchor = 0
    patient_cents: list[float] = []
    abs_delta_cents: list[float] = []
    for row in orders.to_dict("records"):
        session = sessions.get(str(row["session_date"]))
        if session is None:
            missing_anchor += 1
            continue
        limit_price = policy_limit_price(row, session, policy)
        if limit_price is None or not math.isfinite(limit_price) or limit_price <= 0:
            missing_anchor += 1
            continue
        out = dict(row)
        original = float(row["limit_price"])
        side_sign = patient_sign(str(row["side"]))
        patient_delta = (limit_price - original) * side_sign * 100.0
        patient_cents.append(patient_delta)
        abs_delta_cents.append(abs((limit_price - original) * 100.0))
        out["original_limit_price"] = round(original, 6)
        out["limit_price"] = round_cent(limit_price)
        out["limit_placement_policy"] = str(policy["name"])
        out["limit_patient_delta_cents"] = round(patient_delta, 6)
        rows.append(out)
    placed = pd.DataFrame(rows)
    if placed.empty:
        placed = pd.DataFrame(
            columns=list(orders.columns)
            + [
                "original_limit_price",
                "limit_placement_policy",
                "limit_patient_delta_cents",
            ]
        )
    else:
        placed = placed.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    return placed, {
        "missing_anchor_orders": missing_anchor,
        "avg_patient_cents": round(sum(patient_cents) / len(patient_cents), 6) if patient_cents else 0.0,
        "median_patient_cents": round(float(pd.Series(patient_cents).median()), 6) if patient_cents else 0.0,
        "avg_abs_limit_delta_cents": round(sum(abs_delta_cents) / len(abs_delta_cents), 6) if abs_delta_cents else 0.0,
        "changed_limit_orders": sum(1 for value in abs_delta_cents if value > 0.500001),
    }


def policy_limit_price(row: dict[str, Any], session: Any, policy: dict[str, Any]) -> float | None:
    original = float(row["limit_price"])
    side = str(row["side"])
    side_sign = patient_sign(side)
    mode = str(policy["mode"])
    if mode == "session_close":
        return float(session.close[int(row["signal_index"])])
    if mode == "prev_1m_close":
        return float(session.close[max(0, int(row["signal_index"]) - 1)])
    if mode == "original_offset":
        return original + side_sign * float(policy.get("offset_cents", 0.0)) / 100.0
    if mode == "conditional_scale_offset":
        scale = finite_float(row.get("wf_position_scale", row.get("position_scale", 1.0)))
        if scale is None:
            scale = 1.0
        key = "high_offset_cents" if scale >= float(policy["scale_threshold"]) else "low_offset_cents"
        return original + side_sign * float(policy[key]) / 100.0
    if mode == "conditional_gate_offset":
        downscaled = truthy(row.get("wf_ext_open_path_gate_downscaled", False))
        key = "fail_offset_cents" if downscaled else "pass_offset_cents"
        return original + side_sign * float(policy[key]) / 100.0
    if mode == "anchor_retest":
        anchor = anchor_value(row, side, str(policy["anchor"]))
        if anchor is None:
            return None
        candidate = anchor + side_sign * float(policy.get("offset_cents", 0.0)) / 100.0
        return more_patient(original, candidate, side)
    if mode == "range_patient_offset":
        high = finite_float(row.get("tqqq_pre60_high"))
        low = finite_float(row.get("tqqq_pre60_low"))
        if high is None or low is None or high < low:
            return None
        return original + side_sign * (high - low) * float(policy["range_fraction"])
    raise ValueError(f"Unknown policy mode: {mode}")


def anchor_value(row: dict[str, Any], side: str, anchor: str) -> float | None:
    if anchor == "tqqq_pre60_extreme":
        column = "tqqq_pre60_high" if side == "short" else "tqqq_pre60_low"
        return finite_float(row.get(column))
    if anchor == "tqqq_pre60_mid":
        high = finite_float(row.get("tqqq_pre60_high"))
        low = finite_float(row.get("tqqq_pre60_low"))
        if high is None or low is None:
            return None
        return (high + low) / 2.0
    return finite_float(row.get(anchor))


def more_patient(original: float, candidate: float, side: str) -> float:
    if side == "short":
        return max(original, candidate)
    return min(original, candidate)


def patient_sign(side: str) -> float:
    return 1.0 if side == "short" else -1.0


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    try:
        return bool(int(value))
    except Exception:
        return bool(value)


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_net = float(row["validation_total_net_pnl"])
    validation_dd = abs(float(row["validation_max_drawdown"]))
    robustness_case = float(row["fill_through_cents"]) >= 2.0 and float(row["exit_adverse_cents"]) >= 3.0
    return (
        bool(row["manufacturing_pass"]),
        robustness_case,
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        validation_net / max(validation_dd, 1.0),
        validation_net,
        float(row["recent_total_net_pnl"]),
        -float(row["missed_no_touch_orders"]),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended Limit Placement Scan",
        "",
        "## Summary",
        "",
        f"- strategy label: `{summary['strategy_label']}`",
        f"- orders: `{summary['orders']}`",
        f"- policies: {summary['policies']}; scenarios: {summary['scenarios']}; rows: {summary['rows']}",
        f"- no future function added: `{summary['audit']['no_future_function_added']}`",
        f"- no retraining or reselection: `{summary['audit']['no_retraining_or_reselection']}`",
        "",
        "## Top Rows",
        "",
        "| rank | policy | fill | exit adv | avg patient | changed | filled | missed | valid trades | valid win | valid net | valid DD | recent net | pass |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for index, row in enumerate(summary["top_rows"][:20], start=1):
        lines.append(
            f"| {index} | `{row['policy']}` | {row['fill_through_cents']:.0f}c | "
            f"{row['exit_adverse_cents']:.0f}c | {row['avg_patient_cents']:.2f}c | "
            f"{row['changed_limit_orders']} | {row['filled_orders']} | {row['missed_no_touch_orders']} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | {row['manufacturing_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Baseline Rows",
            "",
            "| policy | fill | valid trades | valid win | valid net | valid DD | recent net | pass |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in sorted(summary["baseline_rows"], key=lambda item: float(item["fill_through_cents"])):
        lines.append(
            f"| `{row['policy']}` | {row['fill_through_cents']:.0f}c | {row['validation_trades']} | "
            f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['validation_max_drawdown']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"{row['manufacturing_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Policies are applied to the selected order file only.",
            "- Policies use the order row, the signal bar, the previous 1-minute bar, or extended-hours fields already known by the signal time.",
            "- No fold is reselected and no threshold is refit in this scan.",
            "- Fill replay still starts at `signal_index + 1`.",
            "- `avg patient` is side-normalized: positive means the limit was moved farther from immediate execution.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- policy audit CSV: `{summary['outputs']['policy_audit_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    if summary["trade_files"]:
        lines.extend(["", "## Top Trade Files", ""])
        for key, value in summary["trade_files"].items():
            lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
