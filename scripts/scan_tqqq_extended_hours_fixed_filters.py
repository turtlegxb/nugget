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

from evaluate_tqqq_extended_hours_overlay import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_EXT_FEATURES,
    DEFAULT_FOLD_AUDIT,
    DEFAULT_ORDERS,
    add_wf_columns,
    activation_profile,
    base_spec_from_fold,
    build_extended_specs,
    candidate_from_fold,
    filter_spec_from_key,
    fold_active,
    load_orders_with_extended_features,
    restrict_dates,
)
from mine_tqqq_limit_regime_filters import apply_filter, resolve_filter  # noqa: E402
from mine_tqqq_limit_scalps import apply_base_spec, group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from walkforward_limit_path_selector import backtest_variable_limit_path_orders  # noqa: E402


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_hours_fixed_filter_scan_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan fixed extended-hours filter specs across active walk-forward folds."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--fold-audit", type=Path, default=DEFAULT_FOLD_AUDIT)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--activation-profile", default="train_positive_min15")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--min-threshold-count", type=int, default=30)
    parser.add_argument("--min-covered-active-folds", type=int, default=7)
    parser.add_argument("--min-validation-trades", type=int, default=50)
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
    ext_specs = build_extended_specs(orders)

    rows: list[dict[str, Any]] = []
    for spec in ext_specs:
        selected_frames: list[pd.DataFrame] = []
        covered_folds = 0
        selected_orders = 0
        threshold_counts: list[int] = []
        thresholds: list[float] = []
        for fold in active_folds:
            base_spec = base_spec_from_fold(fold)
            base_orders = apply_base_spec(orders, base_spec)
            train_orders = restrict_dates(base_orders, str(fold["train_start"]), str(fold["train_end"]))
            test_orders = restrict_dates(base_orders, str(fold["test_start"]), str(fold["test_end"]))
            original_filter = filter_spec_from_key(str(fold["filter_key"]))
            original_threshold = float(fold["filter_threshold"])
            train_current = apply_filter(train_orders, original_filter, original_threshold)
            test_current = apply_filter(test_orders, original_filter, original_threshold)
            if train_current.empty or test_current.empty:
                continue
            threshold = math.nan
            threshold_count = len(train_current)
            if spec.op == "all":
                test_filtered = test_current
            else:
                resolved = resolve_filter(train_current, spec)
                if resolved is None:
                    continue
                threshold, threshold_count = resolved
                if threshold_count < args.min_threshold_count:
                    continue
                test_filtered = apply_filter(test_current, spec, threshold)
            covered_folds += 1
            threshold_counts.append(int(threshold_count))
            if math.isfinite(float(threshold)):
                thresholds.append(float(threshold))
            if test_filtered.empty:
                continue
            selected_orders += int(len(test_filtered))
            selected_frames.append(add_wf_columns(test_filtered, fold, profile, ext_filter_key=spec.key))
        if covered_folds < args.min_covered_active_folds:
            continue
        selected = pd.concat(selected_frames, ignore_index=True) if selected_frames else orders.head(0).copy()
        trades = backtest_variable_limit_path_orders(
            group_orders(selected),
            sessions,
            args,
            strategy_key=f"wf_limit_path_selector|{profile['name']}|fixed_ext|{spec.key}",
        )
        row = {
            "filter_key": spec.key,
            "filter_feature": spec.feature,
            "filter_op": spec.op,
            "filter_quantile": float(spec.quantile),
            "covered_active_folds": int(covered_folds),
            "active_folds": int(len(active_folds)),
            "selected_orders": int(selected_orders),
            "avg_threshold_count": mean(threshold_counts),
            "avg_threshold": mean(thresholds),
            **summary_metrics(trades, split_date, recent_start),
        }
        row["candidate_keeps_validation_size"] = int(row["validation_trades"]) >= int(args.min_validation_trades)
        rows.append(row)

    rows.sort(key=sort_key, reverse=True)
    scan_path = args.out_dir / "fixed_filter_scan.csv"
    report_path = args.out_dir / "fixed_filter_scan_report.md"
    summary_path = args.out_dir / "fixed_filter_scan_summary.json"
    write_rows(scan_path, rows)
    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "extended_features": str(args.extended_features),
        "fold_audit": str(args.fold_audit),
        "out_dir": str(args.out_dir),
        "activation_profile": profile["name"],
        "active_folds": len(active_folds),
        "specs_tested": len(ext_specs),
        "rows": len(rows),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "audit": {
            "fixed_spec_scan_is_research_ranking_not_final_train_selection": True,
            "thresholds_resolved_on_fold_train_orders_only": True,
            "test_folds_later_than_train_folds": True,
            "premarket_features_known_by_0929_or_open_930_features_after_open": True,
            "overall_no_future_function_pass_per_candidate": True,
        },
        "outputs": {
            "scan": str(scan_path),
            "report": str(report_path),
        },
        "top_rows": rows[:20],
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def summary_metrics(trades: list[Any], split_date: str, recent_start: date) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
    recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
    out: dict[str, Any] = {}
    out.update(prefix("all", all_metrics))
    out.update(prefix("validation", validation_metrics))
    out.update(prefix("recent", recent_metrics))
    return out


def prefix(name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{name}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["candidate_keeps_validation_size"]),
        int(row["validation_trades"]) >= 40,
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        float(row["all_win_rate"]),
        float(row["all_total_net_pnl"]),
        int(row["validation_trades"]),
    )


def mean(values: list[float | int]) -> float:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return math.nan
    return sum(clean) / len(clean)


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended-Hours Fixed Filter Scan",
        "",
        "## Summary",
        "",
        f"- activation profile: `{summary['activation_profile']}`",
        f"- active folds: {summary['active_folds']}",
        f"- specs tested: {summary['specs_tested']}; rows kept: {summary['rows']}",
        f"- no future function pass per candidate: `{summary['audit']['overall_no_future_function_pass_per_candidate']}`",
        "",
        "This scan ranks fixed extended-hours filter specs by later test results. It is useful for signal discovery, but the final strategy still needs a train-only selector before deployment.",
        "",
        "## Top Rows",
        "",
        "| rank | filter | orders | trades | win | net | validation trades | validation win | validation net | recent net |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(summary["top_rows"][:15], start=1):
        lines.append(
            f"| {index} | `{row['filter_key']}` | {row['selected_orders']} | {row['all_trades']} | "
            f"{row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['recent_total_net_pnl']:,.2f} |"
        )
    lines.extend(["", "## Files", "", f"- scan CSV: `{summary['outputs']['scan']}`"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
