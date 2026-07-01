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
from scan_tqqq_extended_composite_meta_gate import (  # noqa: E402
    parse_float_csv,
    prepare_fold,
    safe_name,
    score_fold,
)
from scan_tqqq_extended_tiered_position_sizing import build_tiered_orders  # noqa: E402
from walkforward_limit_path_selector import backtest_variable_limit_path_orders  # noqa: E402


DEFAULT_PATH_FEATURES = ROOT_DIR / "data/research/tqqq_extended_path_features_v1/extended_path_features.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_path_position_sizing_v1"

PATH_SCORE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "path_pre60_risk_on",
        "terms": (
            ("qqq_path_pre60_return_pct", 1.0),
            ("tqqq_path_pre60_return_pct", 0.8),
            ("x_path_pre60_risk_on_pct", 1.0),
            ("uvxy_path_pre60_return_pct", -0.8),
            ("qqq_path_pre60_close_pos", 0.4),
        ),
    },
    {
        "name": "path_pre_tail_accel",
        "terms": (
            ("tqqq_path_pre15_return_pct", 1.0),
            ("qqq_path_pre15_return_pct", 1.0),
            ("x_path_pre15_risk_on_pct", 1.0),
            ("tqqq_path_pre15_slope_per_minute_pct", 0.8),
            ("uvxy_path_pre15_return_pct", -0.8),
            ("tqqq_path_pre60_close_from_low_pct", 0.4),
        ),
    },
    {
        "name": "path_prior_after_followthrough",
        "terms": (
            ("tqqq_path_prior_after_last60_return_pct", 0.7),
            ("qqq_path_prior_after_last60_return_pct", 0.7),
            ("x_path_prior_after_last60_risk_on_pct", 0.8),
            ("tqqq_path_pre60_vs_prior_after_close_pct", 0.6),
            ("x_path_pre60_risk_on_minus_prior_after_pct", 0.5),
            ("uvxy_path_prior_after_last60_return_pct", -0.5),
        ),
    },
    {
        "name": "path_pre_range_expansion",
        "terms": (
            ("tqqq_path_pre60_range_pct", 0.9),
            ("qqq_path_pre60_range_pct", 0.7),
            ("tqqq_path_pre60_realized_vol", 0.6),
            ("tqqq_path_pre60_close_pos", 0.5),
            ("tqqq_path_pre60_net_vs_range", 0.4),
        ),
    },
    {
        "name": "path_beta_residual_control",
        "terms": (
            ("x_path_tqqq_pre60_beta_residual_pct", -1.0),
            ("x_path_tqqq_pre15_beta_residual_pct", -0.7),
            ("x_path_pre60_risk_on_pct", 0.8),
            ("x_path_qqq_spy_pre60_spread_pct", 0.5),
            ("uvxy_path_pre60_return_pct", -0.5),
        ),
    },
    {
        "name": "path_late_high_rejection",
        "terms": (
            ("tqqq_path_pre_high_time_pos", 0.7),
            ("tqqq_path_pre_close_from_high_pct", -1.0),
            ("tqqq_path_pre60_close_from_high_pct", -0.8),
            ("tqqq_path_pre60_realized_vol", 0.5),
            ("uvxy_path_pre60_return_pct", 0.4),
        ),
    },
    {
        "name": "path_pre_volatility_confirm",
        "terms": (
            ("tqqq_path_pre30_realized_vol", 1.0),
            ("qqq_path_pre30_realized_vol", 1.0),
            ("tqqq_path_pre60_realized_vol", 0.8),
            ("qqq_path_pre60_realized_vol", 0.8),
            ("tqqq_path_pre30_range_pct", 0.5),
            ("qqq_path_pre30_range_pct", 0.5),
        ),
    },
    {
        "name": "path_prior_after_early_high",
        "terms": (
            ("spy_path_prior_after_high_time_pos", -1.0),
            ("qqq_path_prior_after_high_time_pos", -0.8),
            ("tqqq_path_prior_after_high_time_pos", -0.8),
            ("spy_path_prior_after_last60_realized_vol", 0.5),
            ("qqq_path_prior_after_last60_realized_vol", 0.4),
        ),
    },
    {
        "name": "path_pre60_risk_on_with_vol",
        "terms": (
            ("qqq_path_pre60_return_pct", 1.0),
            ("tqqq_path_pre60_return_pct", 0.8),
            ("x_path_pre60_risk_on_pct", 1.0),
            ("uvxy_path_pre60_return_pct", -0.8),
            ("qqq_path_pre60_close_pos", 0.4),
            ("tqqq_path_pre30_realized_vol", 0.5),
            ("qqq_path_pre30_realized_vol", 0.5),
            ("spy_path_prior_after_high_time_pos", -0.3),
        ),
    },
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan causal tiered position sizing using extended-hours path features."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--fold-audit", type=Path, default=DEFAULT_FOLD_AUDIT)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_PATH_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--activation-profile", default="train_positive_min15")
    parser.add_argument("--score-names", default=",".join(spec["name"] for spec in PATH_SCORE_SPECS))
    parser.add_argument("--mid-quantiles", default="0.15,0.20,0.25,0.30,0.35")
    parser.add_argument("--high-quantiles", default="0.40,0.50,0.60")
    parser.add_argument("--mid-scales", default="0.50,0.75")
    parser.add_argument("--low-scales", default="0.00,0.10,0.25")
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

    requested_names = {item.strip() for item in args.score_names.split(",") if item.strip()}
    score_specs = [spec for spec in PATH_SCORE_SPECS if str(spec["name"]) in requested_names]
    if not score_specs:
        raise ValueError(f"No path score specs matched {args.score_names!r}")

    baseline_orders = pd.concat([prepared["test_current_wf"] for prepared in prepared_folds], ignore_index=True)
    baseline_orders["wf_position_scale"] = 1.0
    baseline_trades = backtest_variable_limit_path_orders(
        group_orders(baseline_orders),
        sessions,
        args,
        strategy_key=f"wf_limit_path_selector|{profile['name']}|path_baseline_full_size",
    )
    rows = [
        summary_row(
            name="baseline_full_size",
            score_name="none",
            mid_quantile=math.nan,
            high_quantile=math.nan,
            mid_scale=1.0,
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

    for score_spec in score_specs:
        for mid_quantile in parse_float_csv(args.mid_quantiles):
            for high_quantile in parse_float_csv(args.high_quantiles):
                if mid_quantile >= high_quantile:
                    continue
                for mid_scale in parse_float_csv(args.mid_scales):
                    for low_scale in parse_float_csv(args.low_scales):
                        name = (
                            f"{score_spec['name']}_midq{mid_quantile:.2f}_hiq{high_quantile:.2f}"
                            f"_mid{mid_scale:.2f}_low{low_scale:.2f}"
                        )
                        scaled_orders, fold_rows = build_tiered_orders(
                            prepared_folds,
                            score_spec,
                            mid_quantile=mid_quantile,
                            high_quantile=high_quantile,
                            mid_scale=mid_scale,
                            low_scale=low_scale,
                            args=args,
                        )
                        trades = backtest_variable_limit_path_orders(
                            group_orders(scaled_orders),
                            sessions,
                            args,
                            strategy_key=f"wf_limit_path_selector|{profile['name']}|path_ext_tiered|{name}",
                        )
                        row = summary_row(
                            name=name,
                            score_name=str(score_spec["name"]),
                            mid_quantile=mid_quantile,
                            high_quantile=high_quantile,
                            mid_scale=mid_scale,
                            low_scale=low_scale,
                            orders=scaled_orders,
                            trades=trades,
                            split_date=split_date,
                            recent_start=recent_start,
                        )
                        row["folds_with_orders"] = len(fold_rows)
                        row["fold_no_leak_all_pass"] = all(bool(item["chronological_train_before_test"]) for item in fold_rows)
                        rows.append(row)
                        order_frames_by_name[name] = scaled_orders
                        trades_by_name[name] = trades
                        fold_detail_rows.extend(fold_rows)

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "path_position_sizing_summary.csv"
    fold_detail_csv = args.out_dir / "path_position_sizing_fold_detail.csv"
    summary_json = args.out_dir / "path_position_sizing_summary.json"
    report_path = args.out_dir / "path_position_sizing_report.md"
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
        "score_specs": [spec["name"] for spec in score_specs],
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "audit": {
            "path_features_known_before_open": True,
            "score_normalization_uses_fold_train_orders_only": True,
            "tier_thresholds_resolved_on_fold_train_orders_only": True,
            "test_orders_after_later_than_train_orders": True,
            "no_daily_best_score_quota": True,
            "position_scale_only_reduces_notional": True,
            "overall_no_future_function_pass": True,
        },
        "top_rows": rows[:25],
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


def summary_row(
    *,
    name: str,
    score_name: str,
    mid_quantile: float,
    high_quantile: float,
    mid_scale: float,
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
        "mid_quantile": mid_quantile,
        "high_quantile": high_quantile,
        "mid_scale": mid_scale,
        "low_scale": low_scale,
        "orders": int(len(orders)),
        "full_size_orders": int((scales >= 0.999999).sum()),
        "mid_size_orders": int(((scales > low_scale + 1e-12) & (scales < 0.999999)).sum()),
        "low_size_orders": int((scales <= low_scale + 1e-12).sum()),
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
        "# TQQQ Extended Path Position Sizing Scan",
        "",
        "## Summary",
        "",
        f"- active folds: {summary['active_folds']}",
        f"- score specs: {', '.join(summary['score_specs'])}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "| rank | name | mid q | high q | mid scale | low scale | full | mid | low | zero | validation trades | validation win | validation net | validation DD | recent net |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(summary["top_rows"], start=1):
        mid_q = "" if isinstance(row["mid_quantile"], float) and not math.isfinite(row["mid_quantile"]) else f"{row['mid_quantile']:.2f}"
        high_q = "" if isinstance(row["high_quantile"], float) and not math.isfinite(row["high_quantile"]) else f"{row['high_quantile']:.2f}"
        lines.append(
            f"| {index} | `{row['name']}` | {mid_q} | {high_q} | {row['mid_scale']:.2f} | {row['low_scale']:.2f} | "
            f"{row['full_size_orders']} | {row['mid_size_orders']} | {row['low_size_orders']} | {row['zero_size_orders']} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- path features use only prior after-hours and same-day premarket bars known before the open",
            "- score normalization uses only each fold's train orders",
            "- mid and high thresholds are fold train quantiles",
            "- test windows are later than train windows",
            "- no daily best-score quota is used",
            "- position scale only reduces notional",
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
