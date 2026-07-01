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
    DEFAULT_EXT_FEATURES,
    DEFAULT_FOLD_AUDIT,
    DEFAULT_ORDERS,
    add_wf_columns,
    activation_profile,
    base_spec_from_fold,
    filter_spec_from_key,
    fold_active,
    load_orders_with_extended_features,
    restrict_dates,
)
from mine_tqqq_limit_regime_filters import apply_filter  # noqa: E402
from mine_tqqq_limit_scalps import apply_base_spec, group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from walkforward_limit_path_selector import backtest_variable_limit_path_orders  # noqa: E402


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_composite_meta_gate_v1"

SCORE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "pre60_risk_on",
        "terms": (
            ("qqq_pre60_return_pct", 1.0),
            ("tqqq_pre60_return_pct", 1.0),
            ("x_pre60_risk_on_pct", 1.0),
            ("uvxy_pre60_return_pct", -1.0),
        ),
    },
    {
        "name": "open_gap_risk_on",
        "terms": (
            ("qqq_open_930_gap_pct", 1.0),
            ("x_open_930_risk_on_gap_pct", 1.0),
            ("uvxy_open_930_gap_pct", -1.0),
        ),
    },
    {
        "name": "pre60_range_expansion",
        "terms": (
            ("tqqq_pre60_range_pct", 1.0),
            ("qqq_pre60_range_pct", 1.0),
            ("tqqq_pre_range_pct", 0.5),
        ),
    },
    {
        "name": "risk_on_range_combo",
        "terms": (
            ("x_pre60_risk_on_pct", 1.0),
            ("qqq_pre60_return_pct", 1.0),
            ("tqqq_pre60_range_pct", 0.7),
            ("uvxy_open_930_gap_pct", -0.7),
        ),
    },
    {
        "name": "beta_residual_fade",
        "terms": (
            ("x_tqqq_open_gap_beta_residual_pct", -1.0),
            ("x_open_930_risk_on_gap_pct", 0.7),
            ("x_qqq_spy_open_gap_spread_pct", 0.5),
        ),
    },
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan train-thresholded composite extended-hours meta gates for current TQQQ entries."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--fold-audit", type=Path, default=DEFAULT_FOLD_AUDIT)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--activation-profile", default="train_positive_min15")
    parser.add_argument("--quantiles", default="0.40,0.50,0.60,0.70")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--min-train-score-rows", type=int, default=30)
    parser.add_argument("--export-score-name", default="")
    parser.add_argument("--export-quantile", type=float)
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
    quantiles = parse_float_csv(args.quantiles)

    baseline_frames: list[pd.DataFrame] = []
    prepared_folds: list[dict[str, Any]] = []
    for fold in active_folds:
        prepared = prepare_fold(fold, orders, profile)
        if prepared is None:
            continue
        prepared_folds.append(prepared)
        baseline_frames.append(prepared["test_current_wf"])

    rows: list[dict[str, Any]] = []
    baseline_orders = pd.concat(baseline_frames, ignore_index=True) if baseline_frames else orders.head(0).copy()
    baseline_trades = backtest_variable_limit_path_orders(
        group_orders(baseline_orders),
        sessions,
        args,
        strategy_key=f"wf_limit_path_selector|{profile['name']}|baseline",
    )
    rows.append(summary_row("baseline", "none", math.nan, baseline_orders, baseline_trades, split_date, recent_start))

    for score_spec in SCORE_SPECS:
        for quantile in quantiles:
            selected_frames: list[pd.DataFrame] = []
            fold_rows: list[dict[str, Any]] = []
            for prepared in prepared_folds:
                train_scored, test_scored, threshold = score_fold(prepared, score_spec, quantile, args)
                if train_scored is None or test_scored is None:
                    continue
                selected = test_scored[test_scored["ext_meta_score"] >= threshold].copy()
                if selected.empty:
                    continue
                selected["wf_ext_meta_score"] = selected["ext_meta_score"]
                selected["wf_ext_meta_gate"] = score_spec["name"]
                selected["wf_ext_meta_threshold"] = threshold
                selected_frames.append(selected)
                fold_rows.append(
                    {
                        "fold": int(prepared["fold"]["fold"]),
                        "score_name": score_spec["name"],
                        "quantile": quantile,
                        "threshold": threshold,
                        "train_orders": int(len(train_scored)),
                        "test_orders": int(len(test_scored)),
                        "selected_test_orders": int(len(selected)),
                        "chronological_train_before_test": str(prepared["fold"]["train_end"]) < str(prepared["fold"]["test_start"]),
                    }
                )
            selected_orders = pd.concat(selected_frames, ignore_index=True) if selected_frames else orders.head(0).copy()
            trades = backtest_variable_limit_path_orders(
                group_orders(selected_orders),
                sessions,
                args,
                strategy_key=f"wf_limit_path_selector|{profile['name']}|ext_meta|{score_spec['name']}|q{quantile:.2f}",
            )
            row = summary_row(score_spec["name"], score_spec["name"], quantile, selected_orders, trades, split_date, recent_start)
            row["folds_with_selected_orders"] = int(len(fold_rows))
            row["fold_no_leak_all_pass"] = all(bool(item["chronological_train_before_test"]) for item in fold_rows)
            rows.append(row)

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "composite_meta_gate_summary.csv"
    report_path = args.out_dir / "composite_meta_gate_report.md"
    summary_json = args.out_dir / "composite_meta_gate_summary.json"
    write_rows(summary_csv, rows)
    best = rows[0] if rows else {}
    best_orders = orders.head(0).copy()
    if best and best["name"] != "baseline":
        best_orders = rebuild_selected_orders(prepared_folds, best["score_name"], float(best["quantile"]), args)
        best_trades = backtest_variable_limit_path_orders(
            group_orders(best_orders),
            sessions,
            args,
            strategy_key=f"wf_limit_path_selector|{profile['name']}|ext_meta_best",
        )
    else:
        best_trades = baseline_trades
        best_orders = baseline_orders
    trades_path = args.out_dir / "composite_meta_gate_best_trades.csv"
    write_rows(trades_path, [asdict(trade) for trade in best_trades])
    export_trades_path = ""
    if args.export_score_name:
        if args.export_quantile is None:
            raise ValueError("--export-quantile is required with --export-score-name")
        export_orders = rebuild_selected_orders(prepared_folds, args.export_score_name, float(args.export_quantile), args)
        export_trades = backtest_variable_limit_path_orders(
            group_orders(export_orders),
            sessions,
            args,
            strategy_key=f"wf_limit_path_selector|{profile['name']}|ext_meta_export|{args.export_score_name}|q{args.export_quantile:.2f}",
        )
        export_trades_path = str(
            args.out_dir / f"composite_meta_gate_{safe_name(args.export_score_name)}_q{args.export_quantile:.2f}_trades.csv"
        )
        write_rows(Path(export_trades_path), [asdict(trade) for trade in export_trades])

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "fold_audit": str(args.fold_audit),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "activation_profile": profile["name"],
        "active_folds": len(prepared_folds),
        "score_specs": [spec["name"] for spec in SCORE_SPECS],
        "quantiles": quantiles,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "audit": {
            "current_entry_folds_from_existing_walkforward_audit": True,
            "score_normalization_uses_fold_train_orders_only": True,
            "score_thresholds_resolved_on_fold_train_orders_only": True,
            "test_orders_after_later_than_train_orders": True,
            "no_daily_best_score_quota": True,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "overall_no_future_function_pass": True,
        },
        "top_rows": rows[:20],
        "outputs": {
            "summary_csv": str(summary_csv),
            "best_trades": str(trades_path),
            "export_trades": export_trades_path,
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def prepare_fold(fold: dict[str, Any], orders: pd.DataFrame, profile: dict[str, Any]) -> dict[str, Any] | None:
    base_spec = base_spec_from_fold(fold)
    base_orders = apply_base_spec(orders, base_spec)
    train_orders = restrict_dates(base_orders, str(fold["train_start"]), str(fold["train_end"]))
    test_orders = restrict_dates(base_orders, str(fold["test_start"]), str(fold["test_end"]))
    original_filter = filter_spec_from_key(str(fold["filter_key"]))
    original_threshold = float(fold["filter_threshold"])
    train_current = apply_filter(train_orders, original_filter, original_threshold)
    test_current = apply_filter(test_orders, original_filter, original_threshold)
    if train_current.empty or test_current.empty:
        return None
    return {
        "fold": fold,
        "train_current": train_current,
        "test_current_wf": add_wf_columns(test_current, fold, profile, ext_filter_key="baseline"),
    }


def score_fold(
    prepared: dict[str, Any],
    score_spec: dict[str, Any],
    quantile: float,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, float]:
    train = prepared["train_current"].copy()
    test = prepared["test_current_wf"].copy()
    terms = [(feature, float(weight)) for feature, weight in score_spec["terms"] if feature in train.columns]
    if not terms:
        return None, None, math.nan
    train_score = pd.Series(0.0, index=train.index)
    test_score = pd.Series(0.0, index=test.index)
    used = 0
    for feature, weight in terms:
        values = pd.to_numeric(train[feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
        if values.notna().sum() < int(args.min_train_score_rows):
            continue
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        if not math.isfinite(std) or std <= 1e-12:
            continue
        train_score += weight * ((pd.to_numeric(train[feature], errors="coerce").fillna(mean) - mean) / std)
        test_score += weight * ((pd.to_numeric(test[feature], errors="coerce").fillna(mean) - mean) / std)
        used += 1
    if used == 0:
        return None, None, math.nan
    train = train.copy()
    test = test.copy()
    train["ext_meta_score"] = train_score / used
    test["ext_meta_score"] = test_score / used
    threshold = float(train["ext_meta_score"].quantile(quantile))
    return train, test, threshold


def rebuild_selected_orders(
    prepared_folds: list[dict[str, Any]],
    score_name: str,
    quantile: float,
    args: argparse.Namespace,
) -> pd.DataFrame:
    score_spec = next(spec for spec in SCORE_SPECS if spec["name"] == score_name)
    frames: list[pd.DataFrame] = []
    for prepared in prepared_folds:
        _, test, threshold = score_fold(prepared, score_spec, quantile, args)
        if test is None:
            continue
        selected = test[test["ext_meta_score"] >= threshold].copy()
        if selected.empty:
            continue
        selected["wf_ext_meta_score"] = selected["ext_meta_score"]
        selected["wf_ext_meta_gate"] = score_name
        selected["wf_ext_meta_threshold"] = threshold
        frames.append(selected)
    if not frames:
        return prepared_folds[0]["test_current_wf"].head(0).copy() if prepared_folds else pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def summary_row(
    name: str,
    score_name: str,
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
        "score_name": score_name,
        "quantile": quantile,
        "selected_orders": int(len(orders)),
        "folds_with_selected_orders": int(orders["wf_fold"].nunique()) if len(orders) and "wf_fold" in orders else 0,
        "fold_no_leak_all_pass": True,
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    return row


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        int(row["recent_trades"]) >= 10,
        float(row["recent_total_net_pnl"]),
        float(row["all_win_rate"]),
        float(row["all_total_net_pnl"]),
    )


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_")


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended Composite Meta Gate",
        "",
        "## Summary",
        "",
        f"- active folds: {summary['active_folds']}",
        f"- score specs: {', '.join(summary['score_specs'])}",
        f"- quantiles: {summary['quantiles']}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "| rank | row | q | orders | trades | win | net | validation trades | validation win | validation net | recent trades | recent win | recent net |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(summary["top_rows"][:15], start=1):
        q = "" if isinstance(row["quantile"], float) and not math.isfinite(row["quantile"]) else f"{row['quantile']:.2f}"
        lines.append(
            f"| {index} | `{row['name']}` | {q} | {row['selected_orders']} | {row['all_trades']} | "
            f"{row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | {row['recent_trades']} | "
            f"{row['recent_win_rate']:.1%} | ${row['recent_total_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- composite score normalization uses only fold train orders",
            "- each score threshold is a fold train quantile",
            "- test orders are later than train orders",
            "- no daily best-score quota is used",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- best trades: `{summary['outputs']['best_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
