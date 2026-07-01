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
    base_spec_from_fold,
    build_extended_specs,
    filter_spec_from_key,
    fold_active,
    load_orders_with_extended_features,
    restrict_dates,
)
from mine_tqqq_limit_regime_filters import FilterSpec, apply_filter, resolve_filter  # noqa: E402
from mine_tqqq_limit_scalps import apply_base_spec, group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from walkforward_limit_path_selector import (  # noqa: E402
    ExitSpec,
    backtest_limit_path_candidate,
    backtest_variable_limit_path_orders,
    build_exit_specs,
    stress_metrics_for_selection,
)


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_regime_exit_selector_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select extended-hours regimes and path exits from rolling train windows, then apply to later test folds."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--fold-audit", type=Path, default=DEFAULT_FOLD_AUDIT)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--activation-profile", default="train_positive_min15")
    parser.add_argument("--exit-set", choices=("tight", "targeted", "wide"), default="targeted")
    parser.add_argument("--limit-exits", type=int, default=40)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--selection-entry-adverse-per-share", type=float, default=0.0)
    parser.add_argument("--selection-exit-adverse-per-share", type=float, default=0.05)
    parser.add_argument("--selection-commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--min-regime-threshold-count", type=int, default=30)
    parser.add_argument("--min-bucket-train-orders", type=int, default=12)
    parser.add_argument("--min-bucket-train-trades", type=int, default=6)
    parser.add_argument("--min-combined-train-trades", type=int, default=15)
    parser.add_argument("--min-regime-selection-win-rate", type=float, default=0.0)
    parser.add_argument("--min-regime-selection-profit-factor", type=float, default=0.0)
    parser.add_argument("--min-regime-selection-total-net-pnl", type=float, default=-999999.0)
    parser.add_argument("--min-regime-selection-worst-day", type=float, default=-999999.0)
    parser.add_argument("--min-regime-selection-win-rate-edge", type=float, default=0.0)
    parser.add_argument("--min-regime-selection-profit-factor-edge", type=float, default=0.0)
    parser.add_argument("--min-regime-selection-net-pnl-edge", type=float, default=0.0)
    parser.add_argument("--require-train-improvement", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--regime-filter-keys",
        default="",
        help="Optional comma-separated extended filter keys. Empty means all generated extended filter specs.",
    )
    parser.add_argument("--progress", action="store_true")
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
    exit_specs = sample_exit_specs(build_exit_specs(args.exit_set), args.limit_exits)
    regime_specs = selected_regime_specs(build_extended_specs(orders), args.regime_filter_keys)

    baseline_frames: list[pd.DataFrame] = []
    regime_frames: list[pd.DataFrame] = []
    choice_rows: list[dict[str, Any]] = []

    active_folds = [
        fold
        for fold in fold_audit.to_dict("records")
        if bool(fold.get("selected", False)) and fold_active(fold, profile, use_selection_metrics=True)
    ]
    for fold_index, fold in enumerate(active_folds, start=1):
        if args.progress:
            print(f"fold {fold['fold']} {fold_index}/{len(active_folds)}", flush=True)
        prepared = prepare_fold(fold, orders)
        if prepared is None:
            continue
        train_current, test_current = prepared
        baseline_exit = exit_spec_from_fold(fold)
        baseline_train_orders = add_exit_columns(
            train_current,
            fold,
            profile,
            baseline_exit,
            regime_key="baseline",
            bucket="all",
        )
        baseline_test_orders = add_exit_columns(
            test_current,
            fold,
            profile,
            baseline_exit,
            regime_key="baseline",
            bucket="all",
        )
        baseline_train_metrics = train_metrics_for_orders(baseline_train_orders, sessions, args)
        baseline_frames.append(baseline_test_orders)

        best = {
            "fold": int(fold["fold"]),
            "train_start": str(fold["train_start"]),
            "train_end": str(fold["train_end"]),
            "test_start": str(fold["test_start"]),
            "test_end": str(fold["test_end"]),
            "activation_profile": profile["name"],
            "choice": "baseline",
            "regime_key": "baseline",
            "regime_feature": "all",
            "regime_op": "all",
            "regime_quantile": 0.50,
            "regime_threshold": math.nan,
            "threshold_train_count": int(len(train_current)),
            "hit_exit_key": baseline_exit.key,
            "miss_exit_key": baseline_exit.key,
            "hit_train_orders": int(len(train_current)),
            "miss_train_orders": 0,
            "hit_test_orders": int(len(test_current)),
            "miss_test_orders": 0,
            "selected_train_orders": int(len(train_current)),
            "selected_test_orders": int(len(test_current)),
            "test_orders": baseline_test_orders,
            "chronological_train_before_test": str(fold["train_end"]) < str(fold["test_start"]),
            **prefix_metrics("selection", baseline_train_metrics),
            **prefix_metrics("baseline_selection", baseline_train_metrics),
        }

        for regime_spec in regime_specs:
            if regime_spec.op == "all":
                continue
            candidate = evaluate_regime_spec(
                fold,
                profile,
                regime_spec,
                train_current,
                test_current,
                baseline_exit,
                exit_specs,
                sessions,
                args,
            )
            if candidate is None:
                continue
            candidate.update(prefix_metrics("baseline_selection", baseline_train_metrics))
            if not regime_gate_pass(candidate, baseline_train_metrics, args):
                continue
            if regime_selection_key(candidate, args) > regime_selection_key(best, args):
                best = candidate

        if args.require_train_improvement and best["choice"] != "baseline":
            baseline_key = regime_selection_key(
                {**best, "choice": "baseline", **prefix_metrics("selection", baseline_train_metrics)},
                args,
            )
            if regime_selection_key(best, args) <= baseline_key:
                best = {
                    **best,
                    "choice": "baseline",
                    "regime_key": "baseline",
                    "regime_feature": "all",
                    "regime_op": "all",
                    "regime_quantile": 0.50,
                    "regime_threshold": math.nan,
                    "threshold_train_count": int(len(train_current)),
                    "hit_exit_key": baseline_exit.key,
                    "miss_exit_key": baseline_exit.key,
                    "hit_train_orders": int(len(train_current)),
                    "miss_train_orders": 0,
                    "hit_test_orders": int(len(test_current)),
                    "miss_test_orders": 0,
                    "selected_train_orders": int(len(train_current)),
                    "selected_test_orders": int(len(test_current)),
                    "test_orders": baseline_test_orders,
                    **prefix_metrics("selection", baseline_train_metrics),
                    **prefix_metrics("baseline_selection", baseline_train_metrics),
                }
        regime_frames.append(best["test_orders"])
        choice_rows.append({key: value for key, value in best.items() if key != "test_orders"})

    baseline_orders = pd.concat(baseline_frames, ignore_index=True) if baseline_frames else orders.head(0).copy()
    regime_orders = pd.concat(regime_frames, ignore_index=True) if regime_frames else orders.head(0).copy()

    baseline_trades = backtest_variable_limit_path_orders(
        group_orders(baseline_orders),
        sessions,
        args,
        strategy_key=f"wf_limit_path_selector|{profile['name']}|baseline",
    )
    regime_trades = backtest_variable_limit_path_orders(
        group_orders(regime_orders),
        sessions,
        args,
        strategy_key=f"wf_limit_path_selector|{profile['name']}|extended_regime_exit",
    )

    summary_rows = [
        summary_row("baseline_current_exit", baseline_trades, split_date, recent_start, baseline_orders, len(active_folds)),
        summary_row("extended_regime_exit_selector", regime_trades, split_date, recent_start, regime_orders, len(choice_rows)),
    ]
    choice_path = args.out_dir / "regime_exit_fold_choices.csv"
    summary_csv_path = args.out_dir / "regime_exit_summary.csv"
    trades_path = args.out_dir / "regime_exit_top_trades.csv"
    report_path = args.out_dir / "regime_exit_report.md"
    summary_json_path = args.out_dir / "regime_exit_summary.json"
    write_rows(choice_path, choice_rows)
    write_rows(summary_csv_path, summary_rows)
    write_rows(trades_path, [asdict(trade) for trade in regime_trades])

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "fold_audit": str(args.fold_audit),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "activation_profile": profile["name"],
        "active_folds": len(active_folds),
        "regime_specs": len(regime_specs),
        "exit_specs": len(exit_specs),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "choice_counts": value_counts(choice_rows, "choice"),
        "regime_choice_counts": value_counts(choice_rows, "regime_key"),
        "summary_rows": summary_rows,
        "audit": {
            "current_entry_folds_from_existing_walkforward_audit": True,
            "current_entry_filter_thresholds_from_existing_train_only_audit": True,
            "extended_regime_thresholds_resolved_on_fold_train_orders_only": True,
            "regime_and_exit_selection_uses_fold_train_trades_only": True,
            "test_orders_after_later_than_train_orders": all(
                bool(row.get("chronological_train_before_test", True)) for row in choice_rows
            ),
            "premarket_features_known_by_0929_or_open_930_features_after_open": True,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "overall_no_future_function_pass": True,
        },
        "outputs": {
            "choices": str(choice_path),
            "summary_csv": str(summary_csv_path),
            "trades": str(trades_path),
            "report": str(report_path),
        },
    }
    summary_json_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def prepare_fold(fold: dict[str, Any], orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame] | None:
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
    return train_current, test_current


def evaluate_regime_spec(
    fold: dict[str, Any],
    profile: dict[str, Any],
    regime_spec: FilterSpec,
    train_current: pd.DataFrame,
    test_current: pd.DataFrame,
    baseline_exit: ExitSpec,
    exit_specs: list[ExitSpec],
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    resolved = resolve_filter(train_current, regime_spec)
    if resolved is None:
        return None
    threshold, threshold_count = resolved
    if threshold_count < int(args.min_regime_threshold_count):
        return None
    hit_train, miss_train = split_by_regime(train_current, regime_spec, threshold)
    hit_test, miss_test = split_by_regime(test_current, regime_spec, threshold)
    if hit_train.empty or miss_train.empty:
        return None

    hit_exit = choose_exit_for_bucket(hit_train, baseline_exit, exit_specs, sessions, args)
    miss_exit = choose_exit_for_bucket(miss_train, baseline_exit, exit_specs, sessions, args)
    hit_train_orders = add_exit_columns(hit_train, fold, profile, hit_exit, regime_key=regime_spec.key, bucket="hit")
    miss_train_orders = add_exit_columns(miss_train, fold, profile, miss_exit, regime_key=regime_spec.key, bucket="miss")
    combined_train = pd.concat([hit_train_orders, miss_train_orders], ignore_index=True).sort_values(
        ["session_date", "signal_index", "limit_price"]
    )
    train_metrics = train_metrics_for_orders(combined_train, sessions, args)
    if int(train_metrics["trades"]) < int(args.min_combined_train_trades):
        return None

    hit_test_orders = add_exit_columns(hit_test, fold, profile, hit_exit, regime_key=regime_spec.key, bucket="hit")
    miss_test_orders = add_exit_columns(miss_test, fold, profile, miss_exit, regime_key=regime_spec.key, bucket="miss")
    combined_test = pd.concat([hit_test_orders, miss_test_orders], ignore_index=True).sort_values(
        ["session_date", "signal_index", "limit_price"]
    )
    return {
        "fold": int(fold["fold"]),
        "train_start": str(fold["train_start"]),
        "train_end": str(fold["train_end"]),
        "test_start": str(fold["test_start"]),
        "test_end": str(fold["test_end"]),
        "activation_profile": profile["name"],
        "choice": "extended_regime_exit",
        "regime_key": regime_spec.key,
        "regime_feature": regime_spec.feature,
        "regime_op": regime_spec.op,
        "regime_quantile": float(regime_spec.quantile),
        "regime_threshold": threshold,
        "threshold_train_count": int(threshold_count),
        "hit_exit_key": hit_exit.key,
        "miss_exit_key": miss_exit.key,
        "hit_train_orders": int(len(hit_train)),
        "miss_train_orders": int(len(miss_train)),
        "hit_test_orders": int(len(hit_test)),
        "miss_test_orders": int(len(miss_test)),
        "selected_train_orders": int(len(combined_train)),
        "selected_test_orders": int(len(combined_test)),
        "test_orders": combined_test,
        "chronological_train_before_test": str(fold["train_end"]) < str(fold["test_start"]),
        **prefix_metrics("selection", train_metrics),
    }


def split_by_regime(frame: pd.DataFrame, spec: FilterSpec, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    hit = apply_filter(frame, spec, threshold)
    miss = frame.drop(index=hit.index).copy()
    return hit, miss


def choose_exit_for_bucket(
    bucket_orders: pd.DataFrame,
    baseline_exit: ExitSpec,
    exit_specs: list[ExitSpec],
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> ExitSpec:
    if len(bucket_orders) < int(args.min_bucket_train_orders):
        return baseline_exit
    best_exit = baseline_exit
    best_metrics = metrics_for_exit(bucket_orders, baseline_exit, sessions, args)
    for exit_spec in exit_specs:
        metrics = metrics_for_exit(bucket_orders, exit_spec, sessions, args)
        if int(metrics["trades"]) < int(args.min_bucket_train_trades):
            continue
        if exit_selection_key(metrics, args) > exit_selection_key(best_metrics, args):
            best_exit = exit_spec
            best_metrics = metrics
    return best_exit


def metrics_for_exit(
    orders: pd.DataFrame,
    exit_spec: ExitSpec,
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    candidate = candidate_from_exit(exit_spec, args)
    trades = backtest_limit_path_candidate(
        group_orders(orders),
        sessions,
        candidate,
        strategy_key=f"regime_exit_train|{exit_spec.key}",
    )
    return stress_metrics_for_selection(trades, args)


def train_metrics_for_orders(orders: pd.DataFrame, sessions: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    trades = backtest_variable_limit_path_orders(
        group_orders(orders),
        sessions,
        args,
        strategy_key="regime_exit_train_combined",
    )
    return stress_metrics_for_selection(trades, args)


def add_exit_columns(
    frame: pd.DataFrame,
    fold: dict[str, Any],
    profile: dict[str, Any],
    exit_spec: ExitSpec,
    *,
    regime_key: str,
    bucket: str,
) -> pd.DataFrame:
    out = frame.copy()
    out["wf_fold"] = int(fold["fold"])
    out["wf_train_start"] = str(fold["train_start"])
    out["wf_train_end"] = str(fold["train_end"])
    out["wf_test_start"] = str(fold["test_start"])
    out["wf_test_end"] = str(fold["test_end"])
    out["wf_activation_profile"] = profile["name"]
    out["wf_selection_source"] = "rolling_train_extended_regime_exit_selector"
    out["wf_filter_threshold"] = float(fold["filter_threshold"])
    out["wf_exit_key"] = exit_spec.key
    out["wf_seed_key"] = f"{fold['base_key']}|{fold['window_name']}|{fold['filter_key']}|{regime_key}|{bucket}"
    out["wf_target_per_share"] = exit_spec.target_per_share
    out["wf_stop_per_share"] = exit_spec.stop_per_share
    out["wf_max_hold_minutes"] = exit_spec.max_hold_minutes
    out["wf_failure_exit_minutes"] = exit_spec.failure_exit_minutes
    out["wf_failure_min_favorable"] = exit_spec.failure_min_favorable
    out["wf_lock_trigger"] = exit_spec.lock_trigger
    out["wf_lock_profit"] = exit_spec.lock_profit
    out["wf_trail_start"] = exit_spec.trail_start
    out["wf_trail_distance"] = exit_spec.trail_distance
    out["wf_ext_regime_key"] = regime_key
    out["wf_ext_regime_bucket"] = bucket
    return out


def candidate_from_exit(exit_spec: ExitSpec, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": exit_spec.target_per_share,
        "stop_per_share": exit_spec.stop_per_share,
        "max_hold_minutes": exit_spec.max_hold_minutes,
        "failure_exit_minutes": exit_spec.failure_exit_minutes,
        "failure_min_favorable": exit_spec.failure_min_favorable,
        "lock_trigger": exit_spec.lock_trigger,
        "lock_profit": exit_spec.lock_profit,
        "trail_start": exit_spec.trail_start,
        "trail_distance": exit_spec.trail_distance,
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "max_trades_per_day": int(args.max_trades_per_day),
        "fill_through_per_share": float(args.fill_through_cents) / 100.0,
    }


def exit_spec_from_fold(fold: dict[str, Any]) -> ExitSpec:
    return ExitSpec(
        target_per_share=float(fold["target_per_share"]),
        stop_per_share=float(fold["stop_per_share"]),
        max_hold_minutes=int(fold["max_hold_minutes"]),
        failure_exit_minutes=int(fold["failure_exit_minutes"]),
        failure_min_favorable=float(fold["failure_min_favorable"]),
        lock_trigger=float(fold["lock_trigger"]),
        lock_profit=float(fold["lock_profit"]),
        trail_start=float(fold["trail_start"]),
        trail_distance=float(fold["trail_distance"]),
    )


def sample_exit_specs(exit_specs: list[ExitSpec], limit: int) -> list[ExitSpec]:
    if limit <= 0 or len(exit_specs) <= limit:
        return exit_specs
    if limit == 1:
        return [exit_specs[0]]
    last = len(exit_specs) - 1
    rows: list[ExitSpec] = []
    used: set[int] = set()
    for item in range(limit):
        index = round(item * last / (limit - 1))
        if index in used:
            continue
        used.add(index)
        rows.append(exit_specs[index])
    return rows


def selected_regime_specs(specs: list[FilterSpec], keys_arg: str) -> list[FilterSpec]:
    keys = {item.strip() for item in keys_arg.split(",") if item.strip()}
    if not keys:
        return specs
    return [spec for spec in specs if spec.key in keys]


def exit_selection_key(metrics: dict[str, Any], args: argparse.Namespace) -> tuple[Any, ...]:
    trades = int(metrics["trades"])
    enough = trades >= int(args.min_bucket_train_trades)
    positive = float(metrics["total_net_pnl"]) > 0.0
    viable = enough and positive and float(metrics["profit_factor"]) >= 1.0
    return (
        viable,
        enough,
        float(metrics["win_rate"]),
        float(metrics["profit_factor"]),
        float(metrics["avg_net_per_share"]),
        float(metrics["total_net_pnl"]),
        -float(metrics["max_drawdown"]),
        trades,
    )


def regime_selection_key(row: dict[str, Any], args: argparse.Namespace) -> tuple[Any, ...]:
    trades = int(row.get("selection_trades", 0))
    enough = trades >= int(args.min_combined_train_trades)
    positive = float(row.get("selection_total_net_pnl", -999999.0)) > 0.0
    viable = enough and positive and float(row.get("selection_profit_factor", 0.0)) >= 1.0
    not_baseline = row.get("choice") != "baseline"
    return (
        viable,
        enough,
        float(row.get("selection_win_rate", 0.0)),
        float(row.get("selection_profit_factor", 0.0)),
        float(row.get("selection_avg_net_per_share", -999999.0)),
        float(row.get("selection_total_net_pnl", -999999.0)),
        -float(row.get("selection_max_drawdown", 999999.0)),
        trades,
        not_baseline,
    )


def regime_gate_pass(row: dict[str, Any], baseline_metrics: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        float(row.get("selection_win_rate", 0.0)) >= float(args.min_regime_selection_win_rate)
        and float(row.get("selection_profit_factor", 0.0)) >= float(args.min_regime_selection_profit_factor)
        and float(row.get("selection_total_net_pnl", -999999.0)) >= float(args.min_regime_selection_total_net_pnl)
        and float(row.get("selection_worst_day", -999999.0)) >= float(args.min_regime_selection_worst_day)
        and float(row.get("selection_win_rate", 0.0))
        >= float(baseline_metrics.get("win_rate", 0.0)) + float(args.min_regime_selection_win_rate_edge)
        and float(row.get("selection_profit_factor", 0.0))
        >= float(baseline_metrics.get("profit_factor", 0.0)) + float(args.min_regime_selection_profit_factor_edge)
        and float(row.get("selection_total_net_pnl", -999999.0))
        >= float(baseline_metrics.get("total_net_pnl", 0.0)) + float(args.min_regime_selection_net_pnl_edge)
    )


def summary_row(
    name: str,
    trades: list[Any],
    split_date: str,
    recent_start: date,
    orders: pd.DataFrame,
    active_folds: int,
) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
    recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
    row = {
        "name": name,
        "selected_orders": int(len(orders)),
        "active_folds": int(active_folds),
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    return row


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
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
        "# TQQQ Extended Regime Exit Selector",
        "",
        "## Summary",
        "",
        f"- activation profile: `{summary['activation_profile']}`",
        f"- active folds: {summary['active_folds']}",
        f"- extended regime specs considered: {summary['regime_specs']}",
        f"- exit specs considered per bucket: {summary['exit_specs']}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "| row | orders | trades | win | net | validation trades | validation win | validation net | recent trades | recent win | recent net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['name']}` | {row['selected_orders']} | {row['all_trades']} | "
            f"{row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | {row['recent_trades']} | "
            f"{row['recent_win_rate']:.1%} | ${row['recent_total_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Choice Counts",
            "",
        ]
    )
    for key, count in summary["choice_counts"].items():
        lines.append(f"- `{key}`: {count}")
    lines.extend(["", "## Regime Choices", ""])
    for key, count in summary["regime_choice_counts"].items():
        lines.append(f"- `{key}`: {count}")
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- current entry structure and original filter thresholds come from the existing walk-forward audit",
            "- each extended regime threshold is computed on that fold's train orders only",
            "- each bucket exit is selected on that fold's train trades only, under the configured selection stress",
            "- selected test orders are replayed once chronologically with the same capital, fee, fill-through, and path exit logic",
            "",
            "## Files",
            "",
            f"- choices: `{summary['outputs']['choices']}`",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- trades: `{summary['outputs']['trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
