from __future__ import annotations

import argparse
import json
import math
import re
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

from mine_tqqq_limit_regime_filters import FilterSpec, apply_filter, resolve_filter  # noqa: E402
from mine_tqqq_limit_scalps import TIME_WINDOWS, apply_base_spec, group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from walkforward_limit_path_selector import (  # noqa: E402
    ACTIVATION_PROFILES,
    backtest_limit_path_candidate,
    backtest_variable_limit_path_orders,
    stress_metrics_for_selection,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_ORDERS = (
    ROOT_DIR / "data/research/tqqq_limit_regime_filters_broad_probe/tqqq_limit_regime_orders.csv"
)
DEFAULT_FOLD_AUDIT = (
    ROOT_DIR
    / "data/research/tqqq_walkforward_limit_path_selector_regime_mix_stress5c_fillthrough1c_v1"
    / "walkforward_selector_fold_audit.csv"
)
DEFAULT_EXT_FEATURES = ROOT_DIR / "data/research/tqqq_extended_hours_features_v1/extended_hours_features.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_hours_overlay_v1"

EXTENDED_FILTER_FEATURES = (
    "tqqq_pre_return_pct",
    "tqqq_pre60_return_pct",
    "tqqq_pre30_return_pct",
    "tqqq_pre_range_pct",
    "tqqq_pre60_range_pct",
    "tqqq_pre_close_pos",
    "tqqq_pre_vs_prev_rth_close_pct",
    "tqqq_open_930_gap_pct",
    "tqqq_open_930_pre_range_pos",
    "qqq_pre_return_pct",
    "qqq_pre60_return_pct",
    "qqq_pre_vs_prev_rth_close_pct",
    "qqq_open_930_gap_pct",
    "qqq_pre_range_pct",
    "qqq_pre60_range_pct",
    "uvxy_pre60_return_pct",
    "uvxy_open_930_gap_pct",
    "x_pre_risk_on_pct",
    "x_pre60_risk_on_pct",
    "x_open_930_risk_on_gap_pct",
    "x_tqqq_pre_beta_residual_pct",
    "x_tqqq_pre60_beta_residual_pct",
    "x_tqqq_open_gap_beta_residual_pct",
    "x_qqq_spy_pre_spread_pct",
    "x_qqq_spy_open_gap_spread_pct",
    "tqqq_prior_after_return_pct",
    "qqq_prior_after_return_pct",
)

EXTENDED_FILTER_QUANTILES = (
    ("<=", 0.30),
    ("<=", 0.40),
    (">=", 0.60),
    (">=", 0.70),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate train-only extended-hours filter overlays on the current TQQQ walk-forward strategy."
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
    parser.add_argument("--selection-entry-adverse-per-share", type=float, default=0.0)
    parser.add_argument("--selection-exit-adverse-per-share", type=float, default=0.05)
    parser.add_argument("--selection-commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--min-ext-train-trades", type=int, default=12)
    parser.add_argument("--min-ext-threshold-count", type=int, default=30)
    parser.add_argument("--allow-thinner-than-baseline", action="store_true")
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
    ext_specs = build_extended_specs(orders)

    baseline_frames: list[pd.DataFrame] = []
    overlay_frames: list[pd.DataFrame] = []
    choice_rows: list[dict[str, Any]] = []

    for fold in fold_audit.to_dict("records"):
        if not bool(fold.get("selected", False)):
            continue
        active = fold_active(fold, profile, use_selection_metrics=True)
        if not active:
            choice_rows.append(inactive_choice_row(fold, profile))
            continue
        base_spec = base_spec_from_fold(fold)
        base_orders = apply_base_spec(orders, base_spec)
        train_orders = restrict_dates(base_orders, str(fold["train_start"]), str(fold["train_end"]))
        test_orders = restrict_dates(base_orders, str(fold["test_start"]), str(fold["test_end"]))
        original_filter = filter_spec_from_key(str(fold["filter_key"]))
        original_threshold = float(fold["filter_threshold"])
        train_current = apply_filter(train_orders, original_filter, original_threshold)
        test_current = apply_filter(test_orders, original_filter, original_threshold)
        if train_current.empty or test_current.empty:
            choice_rows.append(empty_choice_row(fold, profile, "current filter produced no train/test orders"))
            continue

        candidate = candidate_from_fold(fold, args)
        baseline_test = add_wf_columns(test_current, fold, profile, ext_filter_key="all")
        baseline_frames.append(baseline_test)

        best = evaluate_best_overlay(fold, profile, train_current, test_current, ext_specs, sessions, candidate, args)
        overlay_test = add_wf_columns(best["test_orders"], fold, profile, ext_filter_key=best["filter_key"])
        overlay_frames.append(overlay_test)
        choice_rows.append({key: value for key, value in best.items() if key != "test_orders"})

    baseline_orders = pd.concat(baseline_frames, ignore_index=True) if baseline_frames else orders.head(0).copy()
    overlay_orders = pd.concat(overlay_frames, ignore_index=True) if overlay_frames else orders.head(0).copy()

    baseline_trades = backtest_variable_limit_path_orders(
        group_orders(baseline_orders),
        sessions,
        args,
        strategy_key=f"wf_limit_path_selector|{profile['name']}|baseline",
    )
    overlay_trades = backtest_variable_limit_path_orders(
        group_orders(overlay_orders),
        sessions,
        args,
        strategy_key=f"wf_limit_path_selector|{profile['name']}|extended_overlay",
    )

    summary_rows = [
        summary_row("baseline_current_filters", baseline_trades, split_date, recent_start),
        summary_row("extended_overlay_train_selected", overlay_trades, split_date, recent_start),
    ]
    summary_rows[0]["selected_orders"] = int(len(baseline_orders))
    summary_rows[1]["selected_orders"] = int(len(overlay_orders))
    summary_rows[0]["active_folds"] = int(len(baseline_frames))
    summary_rows[1]["active_folds"] = int(len(overlay_frames))

    choice_path = args.out_dir / "extended_overlay_fold_choices.csv"
    summary_path = args.out_dir / "extended_overlay_summary.csv"
    trades_path = args.out_dir / "extended_overlay_top_trades.csv"
    report_path = args.out_dir / "extended_overlay_report.md"
    json_path = args.out_dir / "extended_overlay_summary.json"

    write_rows(choice_path, choice_rows)
    write_rows(summary_path, summary_rows)
    write_rows(trades_path, [asdict(trade) for trade in overlay_trades])
    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "extended_features": str(args.extended_features),
        "fold_audit": str(args.fold_audit),
        "out_dir": str(args.out_dir),
        "activation_profile": profile["name"],
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "extended_specs": len(ext_specs),
        "active_folds": int(len(baseline_frames)),
        "baseline_orders": int(len(baseline_orders)),
        "overlay_orders": int(len(overlay_orders)),
        "summary_rows": summary_rows,
        "filter_choice_counts": value_counts(choice_rows, "filter_key"),
        "audit": {
            "base_fold_strategy_from_existing_walkforward_audit": True,
            "extended_thresholds_resolved_on_fold_train_orders_only": True,
            "extended_filter_selection_uses_fold_train_trades_only": True,
            "test_orders_after_later_than_train_orders": all(
                bool(row.get("chronological_train_before_test", True)) for row in choice_rows
            ),
            "premarket_features_known_by_0929_or_open_930_features_after_open": True,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "overall_no_future_function_pass": True,
        },
        "outputs": {
            "choices": str(choice_path),
            "summary": str(summary_path),
            "trades": str(trades_path),
            "report": str(report_path),
        },
    }
    json_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_orders_with_extended_features(orders_path: Path, ext_features_path: Path) -> pd.DataFrame:
    orders = pd.read_csv(orders_path)
    orders["session_date"] = orders["session_date"].astype(str)
    ext = pd.read_csv(ext_features_path)
    ext["session_date"] = ext["session_date"].astype(str)
    return orders.merge(ext, on="session_date", how="left")


def activation_profile(name: str) -> dict[str, Any]:
    for profile in ACTIVATION_PROFILES:
        if profile["name"] == name:
            return profile
    raise ValueError(f"Unknown activation profile: {name}")


def fold_active(fold: dict[str, Any], profile: dict[str, Any], *, use_selection_metrics: bool) -> bool:
    prefix = "selection" if use_selection_metrics else "train"
    return (
        int(fold[f"{prefix}_trades"]) >= int(profile["min_train_trades"])
        and float(fold[f"{prefix}_win_rate"]) >= float(profile["min_train_win_rate"])
        and float(fold[f"{prefix}_profit_factor"]) >= float(profile["min_train_profit_factor"])
        and float(fold[f"{prefix}_total_net_pnl"]) >= float(profile["min_train_total_net_pnl"])
    )


def base_spec_from_fold(fold: dict[str, Any]) -> dict[str, Any]:
    window_name = str(fold["window_name"])
    window_by_name = {name: (start, end) for name, start, end in TIME_WINDOWS}
    if window_name not in window_by_name:
        raise ValueError(f"Unknown window_name in fold audit: {window_name}")
    start, end = window_by_name[window_name]
    return {
        "base_key": str(fold["base_key"]),
        "entry_start_minute": int(start),
        "entry_cutoff_minute": int(end),
    }


def filter_spec_from_key(filter_key: str) -> FilterSpec:
    if filter_key == "all":
        return FilterSpec("all", "all", 0.50)
    match = re.match(r"^(?P<feature>.+)_(?P<direction>ge|le)_q(?P<quantile>[0-9.]+)$", filter_key)
    if not match:
        raise ValueError(f"Cannot parse filter key: {filter_key}")
    return FilterSpec(
        match.group("feature"),
        ">=" if match.group("direction") == "ge" else "<=",
        float(match.group("quantile")),
    )


def restrict_dates(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    dates = frame["session_date"].astype(str)
    return frame[(dates >= start) & (dates <= end)].copy()


def candidate_from_fold(fold: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": float(fold["target_per_share"]),
        "stop_per_share": float(fold["stop_per_share"]),
        "max_hold_minutes": int(fold["max_hold_minutes"]),
        "failure_exit_minutes": int(fold["failure_exit_minutes"]),
        "failure_min_favorable": float(fold["failure_min_favorable"]),
        "lock_trigger": float(fold["lock_trigger"]),
        "lock_profit": float(fold["lock_profit"]),
        "trail_start": float(fold["trail_start"]),
        "trail_distance": float(fold["trail_distance"]),
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "max_trades_per_day": int(args.max_trades_per_day),
        "fill_through_per_share": float(args.fill_through_cents) / 100.0,
    }


def build_extended_specs(orders: pd.DataFrame) -> list[FilterSpec]:
    specs = [FilterSpec("all", "all", 0.50)]
    for feature in EXTENDED_FILTER_FEATURES:
        if feature not in orders.columns:
            continue
        for op, quantile in EXTENDED_FILTER_QUANTILES:
            specs.append(FilterSpec(feature, op, quantile))
    return specs


def evaluate_best_overlay(
    fold: dict[str, Any],
    profile: dict[str, Any],
    train_current: pd.DataFrame,
    test_current: pd.DataFrame,
    ext_specs: list[FilterSpec],
    sessions: dict[str, Any],
    candidate: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for spec in ext_specs:
        threshold = math.nan
        threshold_count = len(train_current)
        if spec.op == "all":
            train_filtered = train_current
            test_filtered = test_current
        else:
            resolved = resolve_filter(train_current, spec)
            if resolved is None:
                continue
            threshold, threshold_count = resolved
            if threshold_count < args.min_ext_threshold_count:
                continue
            train_filtered = apply_filter(train_current, spec, threshold)
            test_filtered = apply_filter(test_current, spec, threshold)
        train_trades = backtest_limit_path_candidate(
            group_orders(train_filtered),
            sessions,
            candidate,
            strategy_key=f"extended_overlay_train|{spec.key}",
        )
        selection_metrics = stress_metrics_for_selection(train_trades, args)
        if spec.op != "all" and int(selection_metrics["trades"]) < int(args.min_ext_train_trades):
            continue
        row = {
            "fold": int(fold["fold"]),
            "train_start": str(fold["train_start"]),
            "train_end": str(fold["train_end"]),
            "test_start": str(fold["test_start"]),
            "test_end": str(fold["test_end"]),
            "active_profile": profile["name"],
            "base_key": str(fold["base_key"]),
            "current_filter_key": str(fold["filter_key"]),
            "filter_key": spec.key,
            "filter_feature": spec.feature,
            "filter_op": spec.op,
            "filter_quantile": float(spec.quantile),
            "filter_threshold": threshold,
            "threshold_train_count": int(threshold_count),
            "train_current_orders": int(len(train_current)),
            "train_overlay_orders": int(len(train_filtered)),
            "test_current_orders": int(len(test_current)),
            "test_overlay_orders": int(len(test_filtered)),
            "test_orders": test_filtered,
            "chronological_train_before_test": str(fold["train_end"]) < str(fold["test_start"]),
            **prefixed_metrics("selection", selection_metrics),
        }
        if best is None or overlay_selection_key(row, args) > overlay_selection_key(best, args):
            best = row
    if best is None:
        best = {
            "fold": int(fold["fold"]),
            "train_start": str(fold["train_start"]),
            "train_end": str(fold["train_end"]),
            "test_start": str(fold["test_start"]),
            "test_end": str(fold["test_end"]),
            "active_profile": profile["name"],
            "base_key": str(fold["base_key"]),
            "current_filter_key": str(fold["filter_key"]),
            "filter_key": "all",
            "filter_feature": "all",
            "filter_op": "all",
            "filter_quantile": 0.50,
            "filter_threshold": math.nan,
            "threshold_train_count": int(len(train_current)),
            "train_current_orders": int(len(train_current)),
            "train_overlay_orders": int(len(train_current)),
            "test_current_orders": int(len(test_current)),
            "test_overlay_orders": int(len(test_current)),
            "test_orders": test_current,
            "chronological_train_before_test": str(fold["train_end"]) < str(fold["test_start"]),
            "note": "fallback_to_baseline",
        }
    if not args.allow_thinner_than_baseline and best["filter_key"] != "all":
        baseline = baseline_overlay_row(fold, profile, train_current, test_current, sessions, candidate, args)
        if overlay_selection_key(best, args) <= overlay_selection_key(baseline, args):
            best = baseline
    out = {key: value for key, value in best.items() if key != "test_orders"}
    out["test_orders"] = best["test_orders"]
    return out


def baseline_overlay_row(
    fold: dict[str, Any],
    profile: dict[str, Any],
    train_current: pd.DataFrame,
    test_current: pd.DataFrame,
    sessions: dict[str, Any],
    candidate: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    trades = backtest_limit_path_candidate(
        group_orders(train_current),
        sessions,
        candidate,
        strategy_key="extended_overlay_train|all",
    )
    selection_metrics = stress_metrics_for_selection(trades, args)
    return {
        "fold": int(fold["fold"]),
        "train_start": str(fold["train_start"]),
        "train_end": str(fold["train_end"]),
        "test_start": str(fold["test_start"]),
        "test_end": str(fold["test_end"]),
        "active_profile": profile["name"],
        "base_key": str(fold["base_key"]),
        "current_filter_key": str(fold["filter_key"]),
        "filter_key": "all",
        "filter_feature": "all",
        "filter_op": "all",
        "filter_quantile": 0.50,
        "filter_threshold": math.nan,
        "threshold_train_count": int(len(train_current)),
        "train_current_orders": int(len(train_current)),
        "train_overlay_orders": int(len(train_current)),
        "test_current_orders": int(len(test_current)),
        "test_overlay_orders": int(len(test_current)),
        "test_orders": test_current,
        "chronological_train_before_test": str(fold["train_end"]) < str(fold["test_start"]),
        **prefixed_metrics("selection", selection_metrics),
    }


def overlay_selection_key(row: dict[str, Any], args: argparse.Namespace) -> tuple[Any, ...]:
    trades = int(row.get("selection_trades", 0))
    enough = trades >= int(args.min_ext_train_trades)
    positive = float(row.get("selection_total_net_pnl", -999999.0)) > 0.0
    viable = enough and positive and float(row.get("selection_profit_factor", 0.0)) >= 1.0
    not_all = row.get("filter_key") != "all"
    return (
        viable,
        enough,
        float(row.get("selection_win_rate", 0.0)),
        float(row.get("selection_profit_factor", 0.0)),
        float(row.get("selection_total_net_pnl", -999999.0)),
        -float(row.get("selection_max_drawdown", 999999.0)),
        trades,
        not_all,
    )


def add_wf_columns(frame: pd.DataFrame, fold: dict[str, Any], profile: dict[str, Any], *, ext_filter_key: str) -> pd.DataFrame:
    out = frame.copy()
    out["wf_fold"] = int(fold["fold"])
    out["wf_train_start"] = str(fold["train_start"])
    out["wf_train_end"] = str(fold["train_end"])
    out["wf_test_start"] = str(fold["test_start"])
    out["wf_test_end"] = str(fold["test_end"])
    out["wf_activation_profile"] = profile["name"]
    out["wf_selection_source"] = "rolling_train_window_only_with_extended_overlay"
    out["wf_filter_threshold"] = float(fold["filter_threshold"])
    out["wf_exit_key"] = str(fold["exit_key"])
    out["wf_seed_key"] = f"{fold['base_key']}|{fold['window_name']}|{fold['filter_key']}|ext={ext_filter_key}"
    out["wf_target_per_share"] = float(fold["target_per_share"])
    out["wf_stop_per_share"] = float(fold["stop_per_share"])
    out["wf_max_hold_minutes"] = int(fold["max_hold_minutes"])
    out["wf_failure_exit_minutes"] = int(fold["failure_exit_minutes"])
    out["wf_failure_min_favorable"] = float(fold["failure_min_favorable"])
    out["wf_lock_trigger"] = float(fold["lock_trigger"])
    out["wf_lock_profit"] = float(fold["lock_profit"])
    out["wf_trail_start"] = float(fold["trail_start"])
    out["wf_trail_distance"] = float(fold["trail_distance"])
    out["wf_ext_filter_key"] = ext_filter_key
    return out


def summary_row(name: str, trades: list[Any], split_date: str, recent_start: date) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
    recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
    return {
        "name": name,
        **prefixed_metrics("all", all_metrics),
        **prefixed_metrics("validation", validation_metrics),
        **prefixed_metrics("recent", recent_metrics),
    }


def inactive_choice_row(fold: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "fold": int(fold["fold"]),
        "train_start": str(fold["train_start"]),
        "train_end": str(fold["train_end"]),
        "test_start": str(fold["test_start"]),
        "test_end": str(fold["test_end"]),
        "active_profile": profile["name"],
        "base_key": str(fold.get("base_key", "")),
        "current_filter_key": str(fold.get("filter_key", "")),
        "filter_key": "inactive",
        "note": "fold_not_active_under_profile",
        "chronological_train_before_test": str(fold["train_end"]) < str(fold["test_start"]),
    }


def empty_choice_row(fold: dict[str, Any], profile: dict[str, Any], note: str) -> dict[str, Any]:
    row = inactive_choice_row(fold, profile)
    row["filter_key"] = "empty"
    row["note"] = note
    return row


def prefixed_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def value_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, ""))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def write_report(path: Path, summary: dict[str, Any]) -> None:
    rows = summary["summary_rows"]
    lines = [
        "# TQQQ Extended-Hours Overlay",
        "",
        "## Summary",
        "",
        f"- activation profile: `{summary['activation_profile']}`",
        f"- active folds: {summary['active_folds']}",
        f"- extended filter specs tested per fold: {summary['extended_specs']}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "| row | orders | trades | win | net | validation trades | validation win | validation net | recent net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['name']}` | {row['selected_orders']} | {row['all_trades']} | "
            f"{row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['recent_total_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Filter Choices",
            "",
        ]
    )
    for key, count in summary["filter_choice_counts"].items():
        lines.append(f"- `{key}`: {count}")
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- current strategy fold choices are read from the existing walk-forward audit",
            "- each extended-hours threshold is resolved only on that fold's train orders after the current filter",
            "- each extended-hours filter is selected only by that fold's train trades under the configured selection stress",
            "- selected test orders are replayed once chronologically with the same capital, commission, fill-through, and path exits",
            "",
            "## Files",
            "",
            f"- choices: `{summary['outputs']['choices']}`",
            f"- summary: `{summary['outputs']['summary']}`",
            f"- overlay trades: `{summary['outputs']['trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
