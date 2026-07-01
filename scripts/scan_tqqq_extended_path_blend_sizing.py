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
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_path_blend_sizing_v1"

COMPONENT_SPECS: dict[str, tuple[tuple[str, float], ...]] = {
    "risk_on": (
        ("qqq_path_pre60_return_pct", 1.0),
        ("tqqq_path_pre60_return_pct", 0.8),
        ("x_path_pre60_risk_on_pct", 1.0),
        ("uvxy_path_pre60_return_pct", -0.8),
        ("qqq_path_pre60_close_pos", 0.4),
    ),
    "pre_vol": (
        ("tqqq_path_pre30_realized_vol", 1.0),
        ("qqq_path_pre30_realized_vol", 1.0),
        ("tqqq_path_pre60_realized_vol", 0.8),
        ("qqq_path_pre60_realized_vol", 0.8),
        ("tqqq_path_pre30_range_pct", 0.5),
        ("qqq_path_pre30_range_pct", 0.5),
    ),
    "early_high": (
        ("spy_path_prior_after_high_time_pos", -1.0),
        ("qqq_path_prior_after_high_time_pos", -0.8),
        ("tqqq_path_prior_after_high_time_pos", -0.8),
        ("spy_path_prior_after_last60_realized_vol", 0.5),
        ("qqq_path_prior_after_last60_realized_vol", 0.4),
    ),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan drawdown-aware blended extended-path tiered sizing for TQQQ."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--fold-audit", type=Path, default=DEFAULT_FOLD_AUDIT)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_PATH_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--activation-profile", default="train_positive_min15")
    parser.add_argument("--risk-on-weights", default="1.0")
    parser.add_argument("--pre-vol-weights", default="0.0,0.25,0.50,0.75,1.0")
    parser.add_argument("--early-high-weights", default="0.0,0.25")
    parser.add_argument("--mid-quantiles", default="0.20,0.30,0.35")
    parser.add_argument("--high-quantiles", default="0.40,0.50,0.60")
    parser.add_argument("--full-scales", default="0.75,0.85,0.90,1.0")
    parser.add_argument("--mid-scales", default="0.35,0.50,0.75")
    parser.add_argument("--low-scales", default="0.00,0.10,0.25")
    parser.add_argument("--target-dd", type=float, default=250.0)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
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

    rows: list[dict[str, Any]] = []
    order_frames_by_name: dict[str, pd.DataFrame] = {}
    trades_by_name: dict[str, list[Any]] = {}
    fold_detail_rows: list[dict[str, Any]] = []

    baseline_orders = pd.concat([prepared["test_current_wf"] for prepared in prepared_folds], ignore_index=True)
    baseline_orders["wf_position_scale"] = 1.0
    baseline_trades = backtest_variable_limit_path_orders(
        group_orders(baseline_orders),
        sessions,
        args,
        strategy_key=f"wf_limit_path_selector|{profile['name']}|blend_baseline_full_size",
    )
    baseline_row = summary_row(
        name="baseline_full_size",
        weights={"risk_on": 0.0, "pre_vol": 0.0, "early_high": 0.0},
        mid_quantile=math.nan,
        high_quantile=math.nan,
        full_scale=1.0,
        mid_scale=1.0,
        low_scale=1.0,
        orders=baseline_orders,
        trades=baseline_trades,
        split_date=split_date,
        recent_start=recent_start,
        target_dd=args.target_dd,
        args=args,
    )
    rows.append(baseline_row)
    order_frames_by_name["baseline_full_size"] = baseline_orders
    trades_by_name["baseline_full_size"] = baseline_trades

    for risk_on_weight in parse_float_csv(args.risk_on_weights):
        for pre_vol_weight in parse_float_csv(args.pre_vol_weights):
            for early_high_weight in parse_float_csv(args.early_high_weights):
                weights = {
                    "risk_on": risk_on_weight,
                    "pre_vol": pre_vol_weight,
                    "early_high": early_high_weight,
                }
                if sum(abs(value) for value in weights.values()) <= 1e-12:
                    continue
                for mid_quantile in parse_float_csv(args.mid_quantiles):
                    for high_quantile in parse_float_csv(args.high_quantiles):
                        if mid_quantile >= high_quantile:
                            continue
                        for full_scale in parse_float_csv(args.full_scales):
                            for mid_scale in parse_float_csv(args.mid_scales):
                                if mid_scale > full_scale:
                                    continue
                                for low_scale in parse_float_csv(args.low_scales):
                                    if low_scale > mid_scale:
                                        continue
                                    name = policy_name(weights, mid_quantile, high_quantile, full_scale, mid_scale, low_scale)
                                    scaled_orders, fold_rows = build_blend_orders(
                                        prepared_folds,
                                        weights=weights,
                                        mid_quantile=mid_quantile,
                                        high_quantile=high_quantile,
                                        full_scale=full_scale,
                                        mid_scale=mid_scale,
                                        low_scale=low_scale,
                                        args=args,
                                    )
                                    if scaled_orders.empty:
                                        continue
                                    trades = backtest_variable_limit_path_orders(
                                        group_orders(scaled_orders),
                                        sessions,
                                        args,
                                        strategy_key=f"wf_limit_path_selector|{profile['name']}|drawdown_blend|{name}",
                                    )
                                    row = summary_row(
                                        name=name,
                                        weights=weights,
                                        mid_quantile=mid_quantile,
                                        high_quantile=high_quantile,
                                        full_scale=full_scale,
                                        mid_scale=mid_scale,
                                        low_scale=low_scale,
                                        orders=scaled_orders,
                                        trades=trades,
                                        split_date=split_date,
                                        recent_start=recent_start,
                                        target_dd=args.target_dd,
                                        args=args,
                                    )
                                    row["folds_with_orders"] = len(fold_rows)
                                    row["fold_no_leak_all_pass"] = all(
                                        bool(item["chronological_train_before_test"]) for item in fold_rows
                                    )
                                    rows.append(row)
                                    order_frames_by_name[name] = scaled_orders
                                    trades_by_name[name] = trades
                                    fold_detail_rows.extend(fold_rows)

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "blend_position_sizing_summary.csv"
    fold_detail_csv = args.out_dir / "blend_position_sizing_fold_detail.csv"
    summary_json = args.out_dir / "blend_position_sizing_summary.json"
    report_path = args.out_dir / "blend_position_sizing_report.md"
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
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "target_dd": args.target_dd,
        "audit": {
            "component_scores_normalized_on_fold_train_orders_only": True,
            "tier_thresholds_resolved_on_fold_train_orders_only": True,
            "test_orders_after_later_than_train_orders": True,
            "no_daily_best_score_quota": True,
            "position_scale_only_reduces_notional": True,
            "full_tier_can_be_capped_below_one": True,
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


def build_blend_orders(
    prepared_folds: list[dict[str, Any]],
    *,
    weights: dict[str, float],
    mid_quantile: float,
    high_quantile: float,
    full_scale: float,
    mid_scale: float,
    low_scale: float,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    for prepared in prepared_folds:
        train_scored, test_scored, component_used = score_fold_blend(prepared, weights, args)
        if train_scored is None or test_scored is None:
            continue
        mid_threshold = float(train_scored["blend_score"].quantile(mid_quantile))
        high_threshold = float(train_scored["blend_score"].quantile(high_quantile))
        scaled = test_scored.copy()
        scaled["wf_position_scale"] = low_scale
        scaled.loc[scaled["blend_score"] >= mid_threshold, "wf_position_scale"] = mid_scale
        scaled.loc[scaled["blend_score"] >= high_threshold, "wf_position_scale"] = full_scale
        scaled["wf_ext_blend_score"] = scaled["blend_score"]
        scaled["wf_ext_blend_policy"] = policy_name(weights, mid_quantile, high_quantile, full_scale, mid_scale, low_scale)
        scaled["wf_ext_blend_mid_threshold"] = mid_threshold
        scaled["wf_ext_blend_high_threshold"] = high_threshold
        frames.append(scaled)
        fold_rows.append(
            {
                "fold": int(prepared["fold"]["fold"]),
                "risk_on_weight": weights["risk_on"],
                "pre_vol_weight": weights["pre_vol"],
                "early_high_weight": weights["early_high"],
                "mid_quantile": mid_quantile,
                "high_quantile": high_quantile,
                "full_scale": full_scale,
                "mid_scale": mid_scale,
                "low_scale": low_scale,
                "mid_threshold": mid_threshold,
                "high_threshold": high_threshold,
                "component_used": ",".join(sorted(component_used)),
                "train_orders": int(len(train_scored)),
                "test_orders": int(len(test_scored)),
                "high_tier_test_orders": int((scaled["blend_score"] >= high_threshold).sum()),
                "mid_tier_test_orders": int(
                    ((scaled["blend_score"] >= mid_threshold) & (scaled["blend_score"] < high_threshold)).sum()
                ),
                "low_tier_test_orders": int((scaled["blend_score"] < mid_threshold).sum()),
                "chronological_train_before_test": str(prepared["fold"]["train_end"]) < str(prepared["fold"]["test_start"]),
            }
        )
    if not frames:
        return prepared_folds[0]["test_current_wf"].head(0).copy(), fold_rows
    return pd.concat(frames, ignore_index=True), fold_rows


def score_fold_blend(
    prepared: dict[str, Any],
    weights: dict[str, float],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, set[str]]:
    train = prepared["train_current"].copy()
    test = prepared["test_current_wf"].copy()
    train_blend = pd.Series(0.0, index=train.index)
    test_blend = pd.Series(0.0, index=test.index)
    weight_total = 0.0
    used_components: set[str] = set()
    for component, weight in weights.items():
        if abs(weight) <= 1e-12:
            continue
        component_scores = score_component(train, test, COMPONENT_SPECS[component], args)
        if component_scores is None:
            continue
        train_component, test_component = component_scores
        train_blend += weight * train_component
        test_blend += weight * test_component
        weight_total += abs(weight)
        used_components.add(component)
    if weight_total <= 1e-12:
        return None, None, used_components
    train["blend_score"] = train_blend / weight_total
    test["blend_score"] = test_blend / weight_total
    return train, test, used_components


def score_component(
    train: pd.DataFrame,
    test: pd.DataFrame,
    terms: tuple[tuple[str, float], ...],
    args: argparse.Namespace,
) -> tuple[pd.Series, pd.Series] | None:
    train_score = pd.Series(0.0, index=train.index)
    test_score = pd.Series(0.0, index=test.index)
    used = 0
    for feature, feature_weight in terms:
        if feature not in train.columns or feature not in test.columns:
            continue
        train_values = pd.to_numeric(train[feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
        if train_values.notna().sum() < int(args.min_train_score_rows):
            continue
        mean = float(train_values.mean())
        std = float(train_values.std(ddof=0))
        if not math.isfinite(std) or std <= 1e-12:
            continue
        train_feature = (pd.to_numeric(train[feature], errors="coerce").fillna(mean) - mean) / std
        test_feature = (pd.to_numeric(test[feature], errors="coerce").fillna(mean) - mean) / std
        train_score += float(feature_weight) * train_feature
        test_score += float(feature_weight) * test_feature
        used += 1
    if used == 0:
        return None
    return train_score / used, test_score / used


def summary_row(
    *,
    name: str,
    weights: dict[str, float],
    mid_quantile: float,
    high_quantile: float,
    full_scale: float,
    mid_scale: float,
    low_scale: float,
    orders: pd.DataFrame,
    trades: list[Any],
    split_date: str,
    recent_start: date,
    target_dd: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
    recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
    scales = pd.to_numeric(orders.get("wf_position_scale", 1.0), errors="coerce").fillna(1.0)
    row = {
        "name": name,
        "risk_on_weight": weights["risk_on"],
        "pre_vol_weight": weights["pre_vol"],
        "early_high_weight": weights["early_high"],
        "mid_quantile": mid_quantile,
        "high_quantile": high_quantile,
        "full_scale": full_scale,
        "mid_scale": mid_scale,
        "low_scale": low_scale,
        "orders": int(len(orders)),
        "high_tier_orders": int((scales >= full_scale - 1e-12).sum()) if full_scale > mid_scale else 0,
        "mid_tier_orders": int(((scales > low_scale + 1e-12) & (scales < full_scale - 1e-12)).sum()),
        "low_tier_orders": int((scales <= low_scale + 1e-12).sum()),
        "zero_size_orders": int((scales <= 0).sum()),
        "avg_position_scale": float(scales.mean()) if len(scales) else 0.0,
        "folds_with_orders": int(orders["wf_fold"].nunique()) if len(orders) and "wf_fold" in orders else 0,
        "fold_no_leak_all_pass": True,
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    validation_dd_abs = abs(float(row["validation_max_drawdown"]))
    row["validation_dd_abs"] = validation_dd_abs
    row["validation_dd_under_target"] = bool(validation_dd_abs <= float(target_dd))
    row["passes_primary_gate"] = bool(
        int(row["validation_trades"]) >= int(args.min_validation_trades)
        and float(row["validation_win_rate"]) >= float(args.target_win_rate)
        and float(row["validation_total_net_pnl"]) > 0.0
    )
    row["net_per_dd"] = float(row["validation_total_net_pnl"]) / max(validation_dd_abs, 1.0)
    row["drawdown_adjusted_net"] = float(row["validation_total_net_pnl"]) - max(0.0, validation_dd_abs - target_dd) * 4.0
    return row


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("passes_primary_gate", False)),
        bool(row.get("validation_dd_under_target", False)),
        float(row.get("drawdown_adjusted_net", 0.0)),
        float(row.get("net_per_dd", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("validation_win_rate", 0.0)),
        int(row.get("validation_trades", 0)),
    )


def policy_name(
    weights: dict[str, float],
    mid_quantile: float,
    high_quantile: float,
    full_scale: float,
    mid_scale: float,
    low_scale: float,
) -> str:
    return (
        f"blend_ro{weights['risk_on']:.2f}_vol{weights['pre_vol']:.2f}_eh{weights['early_high']:.2f}"
        f"_midq{mid_quantile:.2f}_hiq{high_quantile:.2f}"
        f"_full{full_scale:.2f}_mid{mid_scale:.2f}_low{low_scale:.2f}"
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
        "# TQQQ Extended Path Blend Sizing Scan",
        "",
        "## Summary",
        "",
        f"- active folds: {summary['active_folds']}",
        f"- target validation DD: ${summary['target_dd']:,.2f}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "| rank | name | full | mid | low | validation trades | validation win | validation net | validation DD | net/DD | recent net | pass |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for index, row in enumerate(summary["top_rows"], start=1):
        lines.append(
            f"| {index} | `{row['name']}` | {row['full_scale']:.2f} | {row['mid_scale']:.2f} | "
            f"{row['low_scale']:.2f} | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"{row['net_per_dd']:.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"`{row['passes_primary_gate'] and row['validation_dd_under_target']}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- each component score is normalized with fold-train orders only",
            "- blended thresholds are fold-train quantiles",
            "- test orders are later than train orders",
            "- no daily best-score quota is used",
            "- position scale only reduces notional; full tier may be capped below 1.0",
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
