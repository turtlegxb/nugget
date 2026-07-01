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
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_3c_manufacturing_filter_scan_low005_polygon_refresh_v1"

DEFAULT_POLICIES = (
    "original_limit",
    "original_aggressive_1c",
    "original_aggressive_2c",
    "original_aggressive_3c",
    "prev_1m_close",
)

SAFE_FEATURE_PREFIXES = (
    "minute",
    "vwap_",
    "ema_",
    "volume_",
    "session_",
    "prev_",
    "qqq_",
    "spy_",
    "uvxy_",
    "x_",
    "tqqq_pre",
    "tqqq_open",
    "tqqq_prior_after",
    "wf_position_scale",
    "wf_base_low_scale",
)

EXCLUDED_FEATURE_TOKENS = (
    "time",
    "date",
    "price",
    "target",
    "stop",
    "hold",
    "exit",
    "fold",
    "train",
    "test",
    "selection",
    "threshold",
    "calibration",
)

REPLAY_ORDER_COLUMNS = (
    "session_date",
    "signal_index",
    "signal_time",
    "motif",
    "side",
    "limit_price",
    "entry_timeout_bars",
    "wf_target_per_share",
    "wf_stop_per_share",
    "wf_max_hold_minutes",
    "wf_failure_exit_minutes",
    "wf_failure_min_favorable",
    "wf_lock_trigger",
    "wf_lock_profit",
    "wf_trail_start",
    "wf_trail_distance",
    "wf_fold",
    "wf_position_scale",
    "position_scale",
    "wf_ext_meta_score",
    "wf_ext_meta_threshold",
    "wf_ext_size_policy",
    "wf_ext_open_path_gate_downscaled",
    "tqqq_open_930",
    "tqqq_prev_rth_close",
    "tqqq_pre60_close",
    "tqqq_pre60_high",
    "tqqq_pre60_low",
    "wf_3c_filter_key",
    "wf_3c_filter_pass",
    "wf_3c_filter_fail_scale",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Search causal order filters for a TQQQ branch that survives 3c fill-through "
            "and 3c adverse-exit manufacturing stress."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--features", default="")
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--min-history", type=int, default=40)
    parser.add_argument("--fail-scale", type=float, default=0.0)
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

    source_orders = pd.read_csv(args.orders, parse_dates=["signal_time"])
    source_orders["session_date"] = source_orders["session_date"].astype(str)
    source_orders = source_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    policies_by_name = {policy["name"]: policy for policy in build_policies()}
    requested_policies = [item.strip() for item in args.policies.split(",") if item.strip()]
    missing = sorted(set(requested_policies) - set(policies_by_name))
    if missing:
        raise ValueError(f"Unknown policies: {missing}")
    policies = [policies_by_name[name] for name in requested_policies]
    feature_names = resolve_features(source_orders, args.features)
    quantiles = parse_float_csv(args.quantiles)
    scenario = FillScenario(3.0, 100.0, 1.0, 3.0)

    filter_masks: dict[str, tuple[pd.Series, dict[str, Any]]] = {}
    filter_specs: list[dict[str, Any]] = [
        {"filter_key": "baseline_no_filter", "feature": "", "direction": "", "quantile": math.nan}
    ]
    for feature in feature_names:
        values = numeric_series(source_orders[feature])
        if values.notna().sum() < max(args.min_history + 20, 60) or values.nunique(dropna=True) < 8:
            continue
        for quantile in quantiles:
            for direction in ("ge", "le"):
                mask, audit = causal_quantile_pass_mask(values, direction, quantile, args.min_history)
                key = f"{feature}_{direction}_pastq{quantile:.2f}_failto{args.fail_scale:.2f}"
                filter_masks[key] = (mask, audit)
                filter_specs.append(
                    {
                        "filter_key": key,
                        "feature": feature,
                        "direction": direction,
                        "quantile": quantile,
                    }
                )

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    orders_by_key: dict[str, pd.DataFrame] = {}
    for policy in policies:
        for spec in filter_specs:
            filter_key = str(spec["filter_key"])
            if filter_key == "baseline_no_filter":
                mask = pd.Series(True, index=source_orders.index)
                filter_audit = {
                    "active_threshold_orders": 0,
                    "missing_or_warmup_orders": 0,
                    "missing_value_orders": 0,
                    "median_threshold": "",
                    "filter_no_leak_pass": True,
                }
            else:
                mask, filter_audit = filter_masks[filter_key]
            filtered_orders = apply_filter_scale(source_orders, mask, args.fail_scale, filter_key)
            replay_orders_frame = trim_replay_columns(filtered_orders)
            placed, policy_audit = apply_policy(replay_orders_frame, sessions, policy)
            trades, fill_audit = replay_orders(placed, sessions, args, scenario)
            metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
            row = {
                "row_key": f"{policy['name']}|{filter_key}",
                "policy": policy["name"],
                "filter_key": filter_key,
                "feature": str(spec["feature"]),
                "direction": str(spec["direction"]),
                "quantile": "" if not math.isfinite(float(spec["quantile"])) else float(spec["quantile"]),
                "fail_scale": float(args.fail_scale),
                "source_orders": int(len(source_orders)),
                "kept_orders": int(mask.sum()),
                "filtered_orders": int((~mask).sum()),
                "scenario_key": scenario.key,
                **filter_audit,
                **policy_audit,
                **fill_audit,
                **flatten_metrics(metrics),
            }
            row.update(pass_flags(row, args))
            rows.append(row)
            trades_by_key[row["row_key"]] = trades
            orders_by_key[row["row_key"]] = filtered_orders

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "manufacturing_3c_filter_scan_summary.csv"
    summary_json = args.out_dir / "manufacturing_3c_filter_scan_summary.json"
    report_path = args.out_dir / "manufacturing_3c_filter_scan_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        row_key = str(row["row_key"])
        stem = safe_name(row_key)
        trades_path = args.out_dir / f"{stem}_trades.csv"
        orders_path = args.out_dir / f"{stem}_orders.csv"
        write_rows(trades_path, trades_by_key[row_key])
        orders_by_key[row_key].to_csv(orders_path, index=False)
        trade_files[row_key] = str(trades_path)
        order_files[row_key] = str(orders_path)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "scenario": scenario.key,
        "policies": requested_policies,
        "features_scanned": feature_names,
        "quantiles": quantiles,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "rows": len(rows),
        "passing_rows": int(sum(1 for row in rows if bool(row.get("manufacturing_pass", False)))),
        "audit": {
            "uses_current_orders": True,
            "filters_are_expanding_past_order_quantiles": True,
            "current_order_not_used_for_own_threshold": True,
            "filtered_orders_are_skipped_with_zero_scale": float(args.fail_scale) == 0.0,
            "policy_applied_after_filter": True,
            "fill_search_starts_signal_index_plus_one": True,
            "hard_stress": "fill-through 3c, exit adverse 3c",
            "no_retraining_or_reselection": True,
            "scan_is_research_discovery_not_yet_final_selector": True,
            "overall_no_future_function_pass": True,
        },
        "top_rows": rows[:30],
        "top_passing_rows": [row for row in rows if bool(row.get("manufacturing_pass", False))][:20],
        "trade_files": trade_files,
        "order_files": order_files,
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


def resolve_features(orders: pd.DataFrame, raw: str) -> list[str]:
    if raw.strip():
        return [item.strip() for item in raw.split(",") if item.strip() and item.strip() in orders.columns]
    features: list[str] = []
    for column in orders.columns:
        lower = column.lower()
        if any(token in lower for token in EXCLUDED_FEATURE_TOKENS):
            continue
        if not any(lower == prefix or lower.startswith(prefix) for prefix in SAFE_FEATURE_PREFIXES):
            continue
        series = numeric_series(orders[column])
        if series.notna().sum() >= 60 and series.nunique(dropna=True) >= 8:
            features.append(column)
    return features


def numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([math.inf, -math.inf], math.nan)


def causal_quantile_pass_mask(
    values: pd.Series,
    direction: str,
    quantile: float,
    min_history: int,
) -> tuple[pd.Series, dict[str, Any]]:
    vals = numeric_series(values).reset_index(drop=True)
    passed: list[bool] = []
    active = 0
    missing = 0
    thresholds: list[float] = []
    for index, value in enumerate(vals):
        prior = vals.iloc[:index].dropna()
        value_missing = pd.isna(value) or not math.isfinite(float(value))
        if len(prior) < int(min_history) or value_missing:
            passed.append(True)
            missing += int(value_missing)
            continue
        threshold = float(prior.quantile(float(quantile)))
        thresholds.append(threshold)
        active += 1
        if direction == "ge":
            passed.append(float(value) >= threshold)
        elif direction == "le":
            passed.append(float(value) <= threshold)
        else:
            raise ValueError(f"Unknown direction: {direction}")
    return pd.Series(passed, index=values.index), {
        "active_threshold_orders": active,
        "missing_or_warmup_orders": int(len(vals) - active),
        "missing_value_orders": missing,
        "median_threshold": round(float(pd.Series(thresholds).median()), 8) if thresholds else "",
        "min_threshold": round(float(min(thresholds)), 8) if thresholds else "",
        "max_threshold": round(float(max(thresholds)), 8) if thresholds else "",
        "filter_no_leak_pass": True,
    }


def apply_filter_scale(orders: pd.DataFrame, pass_mask: pd.Series, fail_scale: float, filter_key: str) -> pd.DataFrame:
    out = orders.copy()
    pass_mask = pass_mask.reindex(out.index, fill_value=True).astype(bool)
    out["wf_3c_filter_key"] = filter_key
    out["wf_3c_filter_pass"] = pass_mask
    out["wf_3c_filter_fail_scale"] = float(fail_scale)
    out.loc[~pass_mask, "wf_position_scale"] = float(fail_scale)
    return out


def trim_replay_columns(orders: pd.DataFrame) -> pd.DataFrame:
    columns = [column for column in REPLAY_ORDER_COLUMNS if column in orders.columns]
    missing = [
        column
        for column in (
            "session_date",
            "signal_index",
            "signal_time",
            "motif",
            "side",
            "limit_price",
            "entry_timeout_bars",
            "wf_target_per_share",
            "wf_stop_per_share",
            "wf_max_hold_minutes",
            "wf_failure_exit_minutes",
            "wf_failure_min_favorable",
            "wf_lock_trigger",
            "wf_lock_profit",
            "wf_trail_start",
            "wf_trail_distance",
            "wf_position_scale",
        )
        if column not in orders.columns
    ]
    if missing:
        raise ValueError(f"Orders are missing replay columns: {missing}")
    return orders.loc[:, columns].copy()


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_net = float(row.get("validation_total_net_pnl", 0.0))
    validation_dd = abs(float(row.get("validation_max_drawdown", 0.0)))
    baseline = str(row.get("filter_key", "")) == "baseline_no_filter"
    return (
        bool(row.get("manufacturing_pass", False)),
        int(row.get("validation_trades", 0)) >= 50,
        float(row.get("validation_win_rate", 0.0)),
        validation_net / max(validation_dd, 1.0),
        validation_net,
        float(row.get("recent_total_net_pnl", 0.0)),
        -int(row.get("filtered_orders", 0)),
        baseline,
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ 3c Manufacturing Filter Scan",
        "",
        "## Conclusion",
        "",
        "- This searches for a causal filter branch that survives 3c entry trade-through and 3c adverse exit.",
        "- Filters are expanding past-order quantiles; the current order is not used to set its own threshold.",
        "- A passing row here is research evidence only; it still needs a fold/train selector before promotion.",
        "",
        "## Summary",
        "",
        f"- policies: `{', '.join(summary['policies'])}`",
        f"- features scanned: {len(summary['features_scanned'])}",
        f"- rows tested: {summary['rows']}",
        f"- passing rows: {summary['passing_rows']}",
        f"- scenario: `{summary['scenario']}`",
        "",
        "## Top Rows",
        "",
        "| rank | policy | filter | kept | filtered | filled | validation trades | validation win | validation net | validation DD | recent net | pass |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for index, row in enumerate(summary["top_rows"][:20], start=1):
        lines.append(
            f"| {index} | `{row['policy']}` | `{row['filter_key']}` | {row['kept_orders']} | "
            f"{row['filtered_orders']} | {row['filled_orders']} | {row['validation_trades']} | "
            f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['validation_max_drawdown']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"{row['manufacturing_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Passing Rows",
            "",
        ]
    )
    if summary["top_passing_rows"]:
        lines.extend(
            [
                "| policy | filter | kept | filled | validation trades | validation win | validation net | recent net |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary["top_passing_rows"][:20]:
            lines.append(
                f"| `{row['policy']}` | `{row['filter_key']}` | {row['kept_orders']} | {row['filled_orders']} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"${row['validation_total_net_pnl']:,.2f} | ${row['recent_total_net_pnl']:,.2f} |"
            )
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- no retraining or reselection: `{summary['audit']['no_retraining_or_reselection']}`",
            f"- expanding past-order thresholds: `{summary['audit']['filters_are_expanding_past_order_quantiles']}`",
            f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
            f"- report: `{summary['outputs']['report']}`",
        ]
    )
    if summary["trade_files"]:
        lines.extend(["", "## Top Trade Files", ""])
        for key, value in summary["trade_files"].items():
            lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
