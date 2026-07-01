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
    parse_float_csv,
    pass_flags,
    replay_orders,
    safe_name,
    summarize_scopes,
)


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_micro_scale_polygon_refresh_20260627_v3"
    / "low_scale_0p005_orders.csv"
)
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_full_tier_quality_gate_scan_v1"

DEFAULT_FEATURES = (
    "uvxy_path_pre60_return_pct",
    "uvxy_path_pre60_close_pos",
    "uvxy_path_pre60_range_pct",
    "tqqq_path_pre60_return_pct",
    "tqqq_path_pre60_range_pct",
    "tqqq_path_pre60_close_pos",
    "tqqq_path_pre60_realized_vol",
    "tqqq_path_pre_high_time_pos",
    "tqqq_path_pre_close_from_high_pct",
    "qqq_path_pre60_return_pct",
    "qqq_path_pre60_close_pos",
    "x_path_pre60_risk_on_pct",
    "x_path_pre60_risk_on_minus_prior_after_pct",
    "x_path_tqqq_pre60_beta_residual_pct",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan causal extended-time gates for full-tier TQQQ order quality. "
            "Thresholds are fold-train quantiles from extended features; only full-tier failed gates are modified."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    parser.add_argument("--quantiles", default="0.20,0.30,0.40,0.50,0.60,0.70,0.80")
    parser.add_argument("--directions", default="high,low")
    parser.add_argument("--actions", default="zero,low")
    parser.add_argument("--policy", default="scale_full_limit_low_patient_1c")
    parser.add_argument("--fill-through-cents", default="2,3")
    parser.add_argument("--exit-adverse-cents", type=float, default=3.0)
    parser.add_argument("--min-train-feature-sessions", type=int, default=60)
    parser.add_argument("--full-scale-threshold", type=float, default=0.999)
    parser.add_argument("--low-scale", type=float, default=0.005)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=12)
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
    extended = pd.read_csv(args.extended_features)
    extended["session_date"] = extended["session_date"].astype(str)

    features = [item.strip() for item in args.features.split(",") if item.strip()]
    features = [feature for feature in features if feature in orders.columns and feature in extended.columns]
    if not features:
        raise RuntimeError("No requested features are available in both orders and extended feature file")
    directions = [item.strip().lower() for item in args.directions.split(",") if item.strip()]
    actions = [item.strip().lower() for item in args.actions.split(",") if item.strip()]
    if any(direction not in {"high", "low"} for direction in directions):
        raise ValueError(f"Unknown directions: {directions}")
    if any(action not in {"zero", "low"} for action in actions):
        raise ValueError(f"Unknown actions: {actions}")

    policy = find_policy(args.policy)
    scenarios = [
        FillScenario(fill, 100.0, 1.0, float(args.exit_adverse_cents))
        for fill in parse_float_csv(args.fill_through_cents)
    ]

    rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    orders_by_key: dict[str, pd.DataFrame] = {}
    baseline_rows: list[dict[str, Any]] = []

    for scenario in scenarios:
        placed, policy_audit = apply_policy(orders, sessions, policy)
        trades, fill_audit = replay_orders(placed, sessions, args, scenario)
        metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
        row = result_row(
            name="baseline",
            feature="none",
            direction="all",
            quantile=math.nan,
            action="keep_full_tier",
            scenario=scenario,
            source_orders=orders,
            modified_orders=orders,
            policy_audit=policy_audit,
            fill_audit=fill_audit,
            metrics=metrics,
            args=args,
        )
        rows.append(row)
        baseline_rows.append(row)
        trades_by_key[row["row_key"]] = trades
        orders_by_key[row["row_key"]] = orders

    for feature in features:
        for direction in directions:
            for quantile in parse_float_csv(args.quantiles):
                for action in actions:
                    modified, gate_audit, fold_thresholds = apply_full_tier_gate(
                        orders,
                        extended,
                        feature=feature,
                        direction=direction,
                        quantile=quantile,
                        action=action,
                        args=args,
                    )
                    threshold_rows.extend(fold_thresholds)
                    if gate_audit["folds_with_threshold"] == 0:
                        continue
                    for scenario in scenarios:
                        placed, policy_audit = apply_policy(modified, sessions, policy)
                        trades, fill_audit = replay_orders(placed, sessions, args, scenario)
                        metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
                        row = result_row(
                            name=f"{feature}_{direction}_q{quantile:.2f}_{action}",
                            feature=feature,
                            direction=direction,
                            quantile=quantile,
                            action=f"{action}_full_tier_on_gate_fail",
                            scenario=scenario,
                            source_orders=orders,
                            modified_orders=modified,
                            policy_audit={**policy_audit, **gate_audit},
                            fill_audit=fill_audit,
                            metrics=metrics,
                            args=args,
                        )
                        rows.append(row)
                        trades_by_key[row["row_key"]] = trades
                        orders_by_key[row["row_key"]] = modified

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "full_tier_quality_gate_summary.csv"
    threshold_csv = args.out_dir / "full_tier_quality_gate_thresholds.csv"
    summary_json = args.out_dir / "full_tier_quality_gate_summary.json"
    report_path = args.out_dir / "full_tier_quality_gate_report.md"
    write_rows(summary_csv, rows)
    write_rows(threshold_csv, threshold_rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = str(row["row_key"])
        trade_path = args.out_dir / f"{safe_name(key)}_trades.csv"
        orders_path = args.out_dir / f"{safe_name(key)}_orders.csv"
        write_rows(trade_path, trades_by_key[key])
        orders_by_key[key].to_csv(orders_path, index=False)
        trade_files[key] = str(trade_path)
        order_files[key] = str(orders_path)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "features": features,
        "directions": directions,
        "actions": actions,
        "quantiles": parse_float_csv(args.quantiles),
        "policy": policy["name"],
        "scenarios": [scenario.key for scenario in scenarios],
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "rows": len(rows),
        "audit": {
            "full_tier_only_modified": True,
            "low_tier_orders_unchanged": True,
            "thresholds_from_fold_train_extended_features": True,
            "missing_feature_values_fail_full_tier_gate": True,
            "selected_orders_only": True,
            "no_retraining_or_reselection": True,
            "fill_search_starts_signal_index_plus_one": True,
            "no_future_function_added": True,
        },
        "baseline_rows": baseline_rows,
        "top_rows": rows[:30],
        "trade_files": trade_files,
        "order_files": order_files,
        "outputs": {
            "summary_csv": str(summary_csv),
            "threshold_csv": str(threshold_csv),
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


def apply_full_tier_gate(
    orders: pd.DataFrame,
    extended: pd.DataFrame,
    *,
    feature: str,
    direction: str,
    quantile: float,
    action: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    modified = orders.copy()
    modified["wf_ext_full_tier_quality_feature"] = feature
    modified["wf_ext_full_tier_quality_direction"] = direction
    modified["wf_ext_full_tier_quality_quantile"] = quantile
    modified["wf_ext_full_tier_quality_action"] = action
    modified["wf_ext_full_tier_quality_threshold"] = math.nan
    modified["wf_ext_full_tier_quality_pass"] = True
    modified["wf_ext_full_tier_quality_modified"] = False

    thresholds: dict[int, float] = {}
    threshold_rows: list[dict[str, Any]] = []
    for fold, group in modified.groupby("wf_fold", sort=True):
        fold_int = int(fold)
        sample = group.iloc[0]
        train_start = str(sample["wf_train_start"])
        train_end = str(sample["wf_train_end"])
        train = extended[
            (extended["session_date"] >= train_start)
            & (extended["session_date"] <= train_end)
        ].copy()
        values = pd.to_numeric(train[feature], errors="coerce").replace([math.inf, -math.inf], math.nan).dropna()
        threshold = math.nan
        if len(values) >= int(args.min_train_feature_sessions):
            threshold = float(values.quantile(quantile))
            thresholds[fold_int] = threshold
        threshold_rows.append(
            {
                "feature": feature,
                "direction": direction,
                "quantile": quantile,
                "action": action,
                "fold": fold_int,
                "train_start": train_start,
                "train_end": train_end,
                "train_feature_sessions": int(len(values)),
                "threshold": threshold,
                "threshold_available": math.isfinite(threshold),
            }
        )

    scales = pd.to_numeric(modified["wf_position_scale"], errors="coerce").fillna(1.0)
    is_full = scales >= float(args.full_scale_threshold)
    gate_pass: list[bool] = []
    threshold_values: list[float] = []
    for row in modified.to_dict("records"):
        threshold = thresholds.get(int(row["wf_fold"]), math.nan)
        value = finite_float(row.get(feature))
        threshold_values.append(threshold)
        if not math.isfinite(threshold) or value is None:
            gate_pass.append(False)
        elif direction == "high":
            gate_pass.append(value >= threshold)
        else:
            gate_pass.append(value <= threshold)

    modified["wf_ext_full_tier_quality_threshold"] = threshold_values
    modified["wf_ext_full_tier_quality_pass"] = gate_pass
    fail_mask = is_full & ~pd.Series(gate_pass, index=modified.index)
    modified.loc[fail_mask, "wf_ext_full_tier_quality_modified"] = True
    if action == "zero":
        modified.loc[fail_mask, "wf_position_scale"] = 0.0
    elif action == "low":
        modified.loc[fail_mask, "wf_position_scale"] = float(args.low_scale)
    else:
        raise ValueError(f"Unknown action: {action}")

    return modified, {
        "full_tier_orders": int(is_full.sum()),
        "modified_full_tier_orders": int(fail_mask.sum()),
        "remaining_full_tier_orders": int((is_full & ~fail_mask).sum()),
        "low_tier_orders_unchanged": int((~is_full).sum()),
        "folds_with_threshold": int(len(thresholds)),
        "folds_total": int(modified["wf_fold"].nunique()),
    }, threshold_rows


def result_row(
    *,
    name: str,
    feature: str,
    direction: str,
    quantile: float,
    action: str,
    scenario: FillScenario,
    source_orders: pd.DataFrame,
    modified_orders: pd.DataFrame,
    policy_audit: dict[str, Any],
    fill_audit: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    source_scales = pd.to_numeric(source_orders["wf_position_scale"], errors="coerce").fillna(1.0)
    modified_scales = pd.to_numeric(modified_orders["wf_position_scale"], errors="coerce").fillna(1.0)
    is_full = source_scales >= float(args.full_scale_threshold)
    modified_full = is_full & (modified_scales != source_scales)
    row = {
        "row_key": f"{name}|{scenario.key}",
        "name": name,
        "feature": feature,
        "direction": direction,
        "quantile": quantile,
        "action": action,
        "scenario_key": scenario.key,
        "fill_through_cents": scenario.fill_through_cents,
        "exit_adverse_cents": scenario.exit_adverse_cents,
        "source_orders": int(len(source_orders)),
        "full_tier_orders": int(is_full.sum()),
        "modified_full_tier_orders": int(modified_full.sum()),
        "remaining_full_tier_orders": int((is_full & ~modified_full).sum()),
        "low_tier_orders_unchanged": int((~is_full).sum()),
        **policy_audit,
        **fill_audit,
        **flatten_metrics(metrics),
    }
    row.update(pass_flags(row, args))
    return row


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    robust = float(row["fill_through_cents"]) >= 3.0
    validation_net = float(row["validation_total_net_pnl"])
    validation_dd = abs(float(row["validation_max_drawdown"]))
    return (
        bool(row["manufacturing_pass"]),
        robust,
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        validation_net / max(validation_dd, 1.0),
        validation_net,
        float(row["recent_total_net_pnl"]),
        -int(row["modified_full_tier_orders"]),
    )


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended Full-Tier Quality Gate Scan",
        "",
        "## Summary",
        "",
        "- Action: modify only full-tier orders when an extended-time gate fails; low-tier orders are unchanged.",
        "- Tested actions: `zero` means skip failed full-tier orders; `low` means downscale failed full-tier orders to the low scale.",
        "- Thresholds: fold-train quantiles from extended-time features.",
        f"- no future function added: `{summary['audit']['no_future_function_added']}`",
        f"- rows: {summary['rows']}",
        "",
        "## Baseline",
        "",
        "| scenario | validation trades | validation win | validation net | recent trades | recent net | pass |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["baseline_rows"]:
        lines.append(format_baseline_row(row))
    lines.extend(
        [
            "",
            "## Top Rows",
            "",
            "| rank | name | scenario | modified full | validation trades | validation win | validation net | validation DD | recent trades | recent net | pass |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for index, row in enumerate(summary["top_rows"][:24], start=1):
        lines.append(format_result_row(row, index=index))
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- full-tier only modified: `True`",
            "- low-tier orders unchanged: `True`",
            "- thresholds are resolved from each fold's training-period extended features",
            "- missing feature values fail the full-tier gate",
            "- selected orders only; no retraining or reselection",
            "- fill replay starts at `signal_index + 1`",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- threshold CSV: `{summary['outputs']['threshold_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    if summary["trade_files"]:
        lines.extend(["", "## Top Trade Files", ""])
        for key, value in summary["trade_files"].items():
            lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_baseline_row(row: dict[str, Any]) -> str:
    return (
        f"| `{row['scenario_key']}` | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
        f"${row['validation_total_net_pnl']:,.2f} | {row['recent_trades']} | "
        f"${row['recent_total_net_pnl']:,.2f} | {row['manufacturing_pass']} |"
    )


def format_result_row(row: dict[str, Any], *, index: int) -> str:
    return (
        f"| {index} | `{row['name']}` | `{row['scenario_key']}` | {row['modified_full_tier_orders']} | "
        f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
        f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
        f"{row['recent_trades']} | ${row['recent_total_net_pnl']:,.2f} | {row['manufacturing_pass']} |"
    )


if __name__ == "__main__":
    raise SystemExit(main())
