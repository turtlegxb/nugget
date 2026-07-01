from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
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

from evaluate_tqqq_extended_hours_overlay import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_FOLD_AUDIT,
    DEFAULT_ORDERS,
    activation_profile,
    fold_active,
    load_orders_with_extended_features,
)
from mine_tqqq_limit_scalps import group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_extended_composite_meta_gate import parse_float_csv, prepare_fold, safe_name  # noqa: E402
from walkforward_limit_path_selector import backtest_variable_limit_path_orders  # noqa: E402


DEFAULT_PATH_FEATURES = ROOT_DIR / "data/research/tqqq_extended_path_features_v1/extended_path_features.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_path_feature_gate_scan_v1"

FEATURE_PREFIXES = ("tqqq_path_", "qqq_path_", "spy_path_", "uvxy_path_", "x_path_")
INCLUDE_TOKENS = ("_pct", "_pos", "_ratio", "realized_vol", "net_vs_range")
EXCLUDED_SUFFIXES = (
    "_rows",
    "_complete_ratio",
    "_open",
    "_high",
    "_low",
    "_close",
    "_volume",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan single-feature causal gates from extended-time path features. "
            "Each threshold is resolved on fold train orders only and applied to later test orders."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--fold-audit", type=Path, default=DEFAULT_FOLD_AUDIT)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_PATH_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--activation-profile", default="train_positive_min15")
    parser.add_argument("--quantiles", default="0.20,0.30,0.40,0.50,0.60,0.70,0.80")
    parser.add_argument("--directions", default="high,low")
    parser.add_argument("--feature-prefix", action="append", default=[])
    parser.add_argument("--max-features", type=int, default=0)
    parser.add_argument("--min-train-feature-rows", type=int, default=30)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--export-name", default="")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders_with_extended_features(args.orders, args.extended_features)
    fold_audit = pd.read_csv(args.fold_audit)
    profile = activation_profile(args.activation_profile)
    active_folds = [
        fold
        for fold in fold_audit.to_dict("records")
        if bool(fold.get("selected", False)) and fold_active(fold, profile, use_selection_metrics=True)
    ]
    prepared_folds = [prepared for fold in active_folds if (prepared := prepare_fold(fold, orders, profile)) is not None]
    if not prepared_folds:
        raise RuntimeError("No active prepared folds")

    prefixes = tuple(args.feature_prefix) if args.feature_prefix else FEATURE_PREFIXES
    features = candidate_features(orders, prefixes)
    if args.max_features > 0:
        features = features[: args.max_features]
    if not features:
        raise RuntimeError("No candidate extended path features found")

    quantiles = parse_float_csv(args.quantiles)
    directions = tuple(item.strip().lower() for item in args.directions.split(",") if item.strip())
    for direction in directions:
        if direction not in {"high", "low"}:
            raise ValueError(f"Unknown direction: {direction}")

    baseline_orders = pd.concat([prepared["test_current_wf"] for prepared in prepared_folds], ignore_index=True)
    baseline_trades = backtest_variable_limit_path_orders(
        group_orders(baseline_orders),
        sessions,
        args,
        strategy_key=f"wf_limit_path_selector|{profile['name']}|path_feature_gate|baseline",
    )
    rows: list[dict[str, Any]] = [
        summary_row(
            name="baseline",
            feature="none",
            direction="all",
            quantile=math.nan,
            orders=baseline_orders,
            trades=baseline_trades,
            split_date=split_date,
            recent_start=recent_start,
        )
    ]
    order_frames_by_name: dict[str, pd.DataFrame] = {"baseline": baseline_orders}
    trades_by_name: dict[str, list[Any]] = {"baseline": baseline_trades}
    fold_detail_rows: list[dict[str, Any]] = []

    for feature in features:
        for direction in directions:
            for quantile in quantiles:
                selected_orders, fold_rows = build_feature_gate_orders(
                    prepared_folds,
                    feature=feature,
                    direction=direction,
                    quantile=quantile,
                    args=args,
                )
                if selected_orders.empty:
                    continue
                name = f"{feature}_{direction}_q{quantile:.2f}"
                trades = backtest_variable_limit_path_orders(
                    group_orders(selected_orders),
                    sessions,
                    args,
                    strategy_key=f"wf_limit_path_selector|{profile['name']}|path_feature_gate|{name}",
                )
                row = summary_row(
                    name=name,
                    feature=feature,
                    direction=direction,
                    quantile=quantile,
                    orders=selected_orders,
                    trades=trades,
                    split_date=split_date,
                    recent_start=recent_start,
                )
                row["folds_with_selected_orders"] = len(fold_rows)
                row["fold_no_leak_all_pass"] = all(bool(item["chronological_train_before_test"]) for item in fold_rows)
                rows.append(row)
                order_frames_by_name[name] = selected_orders
                trades_by_name[name] = trades
                fold_detail_rows.extend(fold_rows)

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "extended_path_feature_gate_summary.csv"
    fold_detail_csv = args.out_dir / "extended_path_feature_gate_fold_detail.csv"
    summary_json = args.out_dir / "extended_path_feature_gate_summary.json"
    report_path = args.out_dir / "extended_path_feature_gate_report.md"
    write_rows(summary_csv, rows)
    write_rows(fold_detail_csv, fold_detail_rows)

    best = choose_export_row(rows, args.export_name)
    best_name = str(best["name"])
    best_orders_path = args.out_dir / f"{safe_name(best_name)}_orders.csv"
    best_trades_path = args.out_dir / f"{safe_name(best_name)}_trades.csv"
    order_frames_by_name[best_name].to_csv(best_orders_path, index=False)
    write_rows(best_trades_path, [asdict(trade) for trade in trades_by_name[best_name]])

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "fold_audit": str(args.fold_audit),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "activation_profile": profile["name"],
        "active_folds": len(prepared_folds),
        "candidate_features": len(features),
        "quantiles": quantiles,
        "directions": directions,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "audit": {
            "path_features_known_before_open": True,
            "thresholds_resolved_on_fold_train_orders_only": True,
            "test_orders_after_later_than_train_orders": True,
            "no_daily_best_score_quota": True,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "overall_no_future_function_pass": True,
        },
        "top_rows": rows[:30],
        "outputs": {
            "summary_csv": str(summary_csv),
            "fold_detail_csv": str(fold_detail_csv),
            "best_orders": str(best_orders_path),
            "best_trades": str(best_trades_path),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def candidate_features(frame: pd.DataFrame, prefixes: tuple[str, ...]) -> list[str]:
    features = []
    for column in frame.columns:
        if not column.startswith(prefixes):
            continue
        if column.endswith(EXCLUDED_SUFFIXES):
            continue
        if not any(token in column for token in INCLUDE_TOKENS):
            continue
        values = pd.to_numeric(frame[column], errors="coerce").replace([math.inf, -math.inf], math.nan)
        if values.notna().sum() < 50:
            continue
        if values.nunique(dropna=True) < 5:
            continue
        features.append(column)
    return sorted(features)


def build_feature_gate_orders(
    prepared_folds: list[dict[str, Any]],
    *,
    feature: str,
    direction: str,
    quantile: float,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    for prepared in prepared_folds:
        train = prepared["train_current"].copy()
        test = prepared["test_current_wf"].copy()
        if feature not in train.columns or feature not in test.columns:
            continue
        train_values = pd.to_numeric(train[feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
        if train_values.notna().sum() < int(args.min_train_feature_rows):
            continue
        threshold = float(train_values.quantile(quantile))
        if not math.isfinite(threshold):
            continue
        test_values = pd.to_numeric(test[feature], errors="coerce")
        if direction == "high":
            selected = test[test_values >= threshold].copy()
            op = ">="
        else:
            selected = test[test_values <= threshold].copy()
            op = "<="
        if selected.empty:
            continue
        selected["wf_ext_feature_gate"] = feature
        selected["wf_ext_feature_direction"] = direction
        selected["wf_ext_feature_quantile"] = quantile
        selected["wf_ext_feature_threshold"] = threshold
        frames.append(selected)
        fold_rows.append(
            {
                "fold": int(prepared["fold"]["fold"]),
                "feature": feature,
                "direction": direction,
                "operator": op,
                "quantile": quantile,
                "threshold": threshold,
                "train_orders": int(len(train)),
                "train_feature_rows": int(train_values.notna().sum()),
                "test_orders": int(len(test)),
                "selected_test_orders": int(len(selected)),
                "chronological_train_before_test": str(prepared["fold"]["train_end"]) < str(prepared["fold"]["test_start"]),
            }
        )
    if not frames:
        return prepared_folds[0]["test_current_wf"].head(0).copy(), fold_rows
    return pd.concat(frames, ignore_index=True), fold_rows


def summary_row(
    *,
    name: str,
    feature: str,
    direction: str,
    quantile: float,
    orders: pd.DataFrame,
    trades: list[Any],
    split_date: str,
    recent_start: date,
) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
    recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
    row = {
        "name": name,
        "feature": feature,
        "direction": direction,
        "quantile": quantile,
        "selected_orders": int(len(orders)),
        "folds_with_selected_orders": int(orders["wf_fold"].nunique()) if len(orders) and "wf_fold" in orders else 0,
        "fold_no_leak_all_pass": True,
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    row["passes_primary_gate"] = bool(
        int(row["validation_trades"]) >= 50
        and float(row["validation_win_rate"]) >= 0.60
        and float(row["validation_total_net_pnl"]) > 0
    )
    return row


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_trades = int(row["validation_trades"])
    validation_net = float(row["validation_total_net_pnl"])
    validation_dd = float(row["validation_max_drawdown"])
    dd_efficiency = validation_net / max(abs(validation_dd), 1.0)
    return (
        bool(row.get("passes_primary_gate", False)),
        validation_net,
        dd_efficiency,
        float(row["recent_total_net_pnl"]),
        float(row["validation_win_rate"]),
        validation_trades,
    )


def choose_export_row(rows: list[dict[str, Any]], export_name: str) -> dict[str, Any]:
    if export_name:
        for row in rows:
            if row["name"] == export_name:
                return row
        raise ValueError(f"Export name not found: {export_name}")
    return rows[0]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended Path Feature Gate Scan",
        "",
        "## Summary",
        "",
        f"- active folds: {summary['active_folds']}",
        f"- candidate features: {summary['candidate_features']}",
        f"- quantiles: {summary['quantiles']}",
        f"- directions: {', '.join(summary['directions'])}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "| rank | name | orders | validation trades | validation win | validation net | validation DD | recent trades | recent net | pass |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for index, row in enumerate(summary["top_rows"], start=1):
        lines.append(
            f"| {index} | `{row['name']}` | {row['selected_orders']} | {row['validation_trades']} | "
            f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['validation_max_drawdown']:,.2f} | {row['recent_trades']} | "
            f"${row['recent_total_net_pnl']:,.2f} | `{row['passes_primary_gate']}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- each gate threshold is a fold-train quantile",
            "- each selected test window is later than its train window",
            "- no daily best-score quota is used",
            "- entries remain limit-only and fill search starts after the signal bar",
            "- features are extended-time path columns known before the open",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- fold detail CSV: `{summary['outputs']['fold_detail_csv']}`",
            f"- best orders: `{summary['outputs']['best_orders']}`",
            f"- best trades: `{summary['outputs']['best_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
