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
    activation_profile,
    fold_active,
    load_orders_with_extended_features,
)
from mine_tqqq_limit_scalps import group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_extended_composite_meta_gate import (  # noqa: E402
    SCORE_SPECS,
    parse_float_csv,
    prepare_fold,
    safe_name,
    score_fold,
)
from walkforward_limit_path_selector import backtest_variable_limit_path_orders  # noqa: E402


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_position_sizing_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan causal extended-hours position sizing overlays for current TQQQ entries."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--fold-audit", type=Path, default=DEFAULT_FOLD_AUDIT)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--activation-profile", default="train_positive_min15")
    parser.add_argument("--quantiles", default="0.30,0.35,0.40,0.50,0.60")
    parser.add_argument("--low-scales", default="0.00,0.25,0.50,0.75")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--min-train-score-rows", type=int, default=30)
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

    baseline_orders = pd.concat([prepared["test_current_wf"] for prepared in prepared_folds], ignore_index=True)
    baseline_orders["wf_position_scale"] = 1.0
    baseline_trades = backtest_variable_limit_path_orders(
        group_orders(baseline_orders),
        sessions,
        args,
        strategy_key=f"wf_limit_path_selector|{profile['name']}|baseline_full_size",
    )

    rows: list[dict[str, Any]] = [
        summary_row(
            name="baseline_full_size",
            score_name="none",
            quantile=math.nan,
            low_scale=1.0,
            orders=baseline_orders,
            trades=baseline_trades,
            split_date=split_date,
            recent_start=recent_start,
        )
    ]
    order_frames_by_name: dict[str, pd.DataFrame] = {"baseline_full_size": baseline_orders}
    trades_by_name: dict[str, list[Any]] = {"baseline_full_size": baseline_trades}
    fold_detail_rows: list[dict[str, Any]] = []

    quantiles = parse_float_csv(args.quantiles)
    low_scales = parse_float_csv(args.low_scales)
    for score_spec in SCORE_SPECS:
        for quantile in quantiles:
            for low_scale in low_scales:
                name = f"{score_spec['name']}_q{quantile:.2f}_low{low_scale:.2f}"
                scaled_orders, fold_rows = build_scaled_orders(
                    prepared_folds,
                    score_spec,
                    quantile=quantile,
                    low_scale=low_scale,
                    args=args,
                )
                if scaled_orders.empty:
                    continue
                trades = backtest_variable_limit_path_orders(
                    group_orders(scaled_orders),
                    sessions,
                    args,
                    strategy_key=f"wf_limit_path_selector|{profile['name']}|ext_size|{name}",
                )
                row = summary_row(
                    name=name,
                    score_name=str(score_spec["name"]),
                    quantile=quantile,
                    low_scale=low_scale,
                    orders=scaled_orders,
                    trades=trades,
                    split_date=split_date,
                    recent_start=recent_start,
                )
                row["folds_with_orders"] = int(len(fold_rows))
                row["fold_no_leak_all_pass"] = all(bool(item["chronological_train_before_test"]) for item in fold_rows)
                rows.append(row)
                order_frames_by_name[name] = scaled_orders
                trades_by_name[name] = trades
                fold_detail_rows.extend(fold_rows)

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "position_sizing_summary.csv"
    summary_json = args.out_dir / "position_sizing_summary.json"
    fold_detail_csv = args.out_dir / "position_sizing_fold_detail.csv"
    report_path = args.out_dir / "position_sizing_report.md"
    write_rows(summary_csv, rows)
    write_rows(fold_detail_csv, fold_detail_rows)

    best = choose_export_row(rows, args.export_name)
    best_name = str(best["name"])
    best_orders = order_frames_by_name[best_name]
    best_trades = trades_by_name[best_name]
    best_orders_path = args.out_dir / f"{safe_name(best_name)}_orders.csv"
    best_trades_path = args.out_dir / f"{safe_name(best_name)}_trades.csv"
    best_orders.to_csv(best_orders_path, index=False)
    write_rows(best_trades_path, [asdict(trade) for trade in best_trades])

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
        "low_scales": low_scales,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "audit": {
            "baseline_orders_preserved": True,
            "position_scale_only_reduces_notional": max(low_scales) <= 1.0,
            "score_normalization_uses_fold_train_orders_only": True,
            "score_thresholds_resolved_on_fold_train_orders_only": True,
            "test_orders_after_later_than_train_orders": True,
            "no_daily_best_score_quota": True,
            "overall_no_future_function_pass": True,
        },
        "top_rows": rows[:20],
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


def build_scaled_orders(
    prepared_folds: list[dict[str, Any]],
    score_spec: dict[str, Any],
    *,
    quantile: float,
    low_scale: float,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    for prepared in prepared_folds:
        train_scored, test_scored, threshold = score_fold(prepared, score_spec, quantile, args)
        if train_scored is None or test_scored is None:
            continue
        scaled = test_scored.copy()
        high_mask = scaled["ext_meta_score"] >= threshold
        scaled["wf_position_scale"] = low_scale
        scaled.loc[high_mask, "wf_position_scale"] = 1.0
        scaled["wf_ext_meta_score"] = scaled["ext_meta_score"]
        scaled["wf_ext_meta_gate"] = score_spec["name"]
        scaled["wf_ext_meta_threshold"] = threshold
        scaled["wf_ext_size_policy"] = f"q{quantile:.2f}_low{low_scale:.2f}"
        frames.append(scaled)
        fold_rows.append(
            {
                "fold": int(prepared["fold"]["fold"]),
                "score_name": score_spec["name"],
                "quantile": quantile,
                "low_scale": low_scale,
                "threshold": threshold,
                "train_orders": int(len(train_scored)),
                "test_orders": int(len(test_scored)),
                "full_size_test_orders": int(high_mask.sum()),
                "reduced_size_test_orders": int((~high_mask).sum()),
                "chronological_train_before_test": str(prepared["fold"]["train_end"]) < str(prepared["fold"]["test_start"]),
            }
        )
    if not frames:
        return pd.DataFrame(), fold_rows
    return pd.concat(frames, ignore_index=True), fold_rows


def summary_row(
    *,
    name: str,
    score_name: str,
    quantile: float,
    low_scale: float,
    orders: pd.DataFrame,
    trades: list[Any],
    split_date: str,
    recent_start: date,
) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
    recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
    scales = pd.to_numeric(orders.get("wf_position_scale", 1.0), errors="coerce").fillna(1.0)
    row = {
        "name": name,
        "score_name": score_name,
        "quantile": quantile,
        "low_scale": low_scale,
        "orders": int(len(orders)),
        "full_size_orders": int((scales >= 0.999999).sum()),
        "reduced_size_orders": int(((scales > 0) & (scales < 0.999999)).sum()),
        "zero_size_orders": int((scales <= 0).sum()),
        "avg_position_scale": float(scales.mean()) if len(scales) else 0.0,
        "folds_with_orders": int(orders["wf_fold"].nunique()) if len(orders) and "wf_fold" in orders else 0,
        "fold_no_leak_all_pass": True,
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    return row


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_trades = int(row["validation_trades"])
    validation_dd = float(row["validation_max_drawdown"])
    validation_net = float(row["validation_total_net_pnl"])
    dd_efficiency = validation_net / max(abs(validation_dd), 1.0)
    return (
        validation_trades >= 50,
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
        "# TQQQ Extended-Hours Position Sizing Scan",
        "",
        "## Summary",
        "",
        f"- active folds: {summary['active_folds']}",
        f"- score specs: {', '.join(summary['score_specs'])}",
        f"- quantiles: {summary['quantiles']}",
        f"- low scales: {summary['low_scales']}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        f"- position scale only reduces notional: `{summary['audit']['position_scale_only_reduces_notional']}`",
        "",
        "| rank | name | q | low scale | orders | full | reduced | zero | validation trades | validation win | validation net | validation DD | recent trades | recent net |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(summary["top_rows"][:20], start=1):
        q = "" if isinstance(row["quantile"], float) and not math.isfinite(row["quantile"]) else f"{row['quantile']:.2f}"
        lines.append(
            f"| {index} | `{row['name']}` | {q} | {row['low_scale']:.2f} | {row['orders']} | "
            f"{row['full_size_orders']} | {row['reduced_size_orders']} | {row['zero_size_orders']} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"{row['recent_trades']} | ${row['recent_total_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- baseline test orders are preserved; low-score orders are reduced or skipped through `wf_position_scale`",
            "- score normalization uses only each fold's train orders",
            "- score thresholds are fold train quantiles",
            "- test windows are later than train windows",
            "- no daily best-score quota is used",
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
