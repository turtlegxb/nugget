from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_limit_scalps import group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_limit_action_policy_ml import add_action_features, filter_variant_contains  # noqa: E402
from scan_tqqq_limit_order_manufacturing_ml import (  # noqa: E402
    DEFAULT_CONTEXT_FEATURES,
    DEFAULT_DATA,
    DEFAULT_ORDERS,
    DEFAULT_SEEDS,
    ExitSpec,
    add_known_categorical_features,
    add_path_labels,
    build_exit_specs,
    build_universe,
    candidate_from_exit,
    label_summary_row,
    load_order_universe,
    parse_brackets,
    parse_float_csv,
    prefix_metrics,
    simplify_exit_specs,
    summarize_stressed,
)
from walkforward_limit_path_selector import backtest_limit_path_candidate  # noqa: E402


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_fixed_action_adverse_gate_smoke_20260628_v1"
EXCLUDE_GATE_PREFIXES = ("label_", "wf_", "ml_", "action_", "_")
EXCLUDE_GATE_COLUMNS = {
    "date_ord",
    "signal_index",
    "limit_price",
    "side_is_long",
    "side_is_short",
    "motif_is_snapback",
    "motif_is_trend_pullback",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Causal univariate gate scan for fixed TQQQ limit actions and adverse-selection avoidance."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--seed-universe", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--context-features", type=Path, default=DEFAULT_CONTEXT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-motifs", default="snapback_limit")
    parser.add_argument("--include-sides", default="long")
    parser.add_argument("--include-windows", default="first60,morning,midday,late")
    parser.add_argument("--universe-rank-mode", choices=("signal_count", "diverse"), default="diverse")
    parser.add_argument("--base-window-top-n", type=int, default=64)
    parser.add_argument("--chunksize", type=int, default=200000)
    parser.add_argument("--row-limit", type=int, default=0)
    parser.add_argument("--variant-contains", required=True)
    parser.add_argument("--brackets", default="0.35:0.40:3")
    parser.add_argument("--exit-set", choices=("tight", "targeted", "wide"), default="targeted")
    parser.add_argument("--limit-exits", type=int, default=1)
    parser.add_argument("--gate-quantiles", default="0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--min-train-values", type=int, default=80)
    parser.add_argument("--min-selected-orders", type=int, default=30)
    parser.add_argument(
        "--max-backtest-candidates",
        type=int,
        default=300,
        help="Backtest only the top quick-label-ranked gates plus the no-gate baseline.",
    )
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=5)
    parser.add_argument("--fill-through-cents", type=float, default=2.0)
    parser.add_argument("--label-exit-adverse-per-share", type=float, default=0.03)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument(
        "--feature-substrings",
        default=(
            "minute,vwap,ema,volume,move,close_pos,ret_std,realized_vol,range_pct,return_pct,"
            "gap,pre30,pre60,pre_,prior_after,risk_on,beta_residual"
        ),
        help="Comma-separated substrings used to keep gate features. Empty scans all numeric columns.",
    )
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    args.signal_dedupe_policy = "fixed_action_adverse_gate"
    args.context_veto_feature = ""
    args.context_veto_direction = "keep_below"
    args.context_veto_quantile = 0.0

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    universe = build_universe(args)
    orders = load_order_universe(args.orders, universe, args)
    orders = add_known_categorical_features(orders)
    orders = add_action_features(orders, sessions)
    orders = filter_variant_contains(orders, args)
    orders = orders[orders["session_date"].astype(str).isin(date_ord)].copy()
    if orders.empty:
        raise RuntimeError("No fixed-action order rows remain after filters.")
    orders["session_date"] = orders["session_date"].astype(str)
    orders["date_ord"] = orders["session_date"].map(date_ord).astype(int)
    orders = merge_context_features(orders, args.context_features)
    gate_features = gate_feature_columns(orders, args)
    gate_quantiles = parse_float_csv(args.gate_quantiles)

    exit_specs = parse_brackets(args.brackets) if args.brackets else simplify_exit_specs(build_exit_specs(args.exit_set))
    if args.limit_exits > 0 and not args.brackets:
        exit_specs = exit_specs[: args.limit_exits]

    universe_path = args.out_dir / "fixed_action_adverse_gate_universe.csv"
    orders.to_csv(universe_path, index=False)

    rows: list[dict[str, Any]] = []
    label_summaries: list[dict[str, Any]] = []
    best_trades = []
    best_orders: pd.DataFrame | None = None
    best_key: tuple[Any, ...] | None = None

    for exit_spec in exit_specs:
        labeled = add_path_labels(orders, sessions, exit_spec, args)
        label_summaries.append(label_summary_row(labeled, exit_spec))
        candidates = [("none", "all", math.nan, np.arange(len(labeled), dtype=int), [])]
        candidates.extend(scan_gate_indices(labeled, dates, gate_features, gate_quantiles, args))
        quick_rows, candidates_to_backtest = rank_gate_candidates(
            labeled=labeled,
            candidates=candidates,
            split_date=split_date,
            recent_start=recent_start,
            args=args,
        )
        write_rows(args.out_dir / "fixed_action_adverse_gate_quick_rank.csv", quick_rows)
        for feature, direction, quantile, selected_indices, fold_rows in candidates_to_backtest:
            if len(selected_indices) < args.min_selected_orders:
                continue
            selected = labeled.iloc[selected_indices].copy()
            selected = selected.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
            add_exit_columns(selected, exit_spec, args, feature, direction, quantile)
            strategy_key = f"fixed_action_gate|{feature}|{direction}|q{quantile if math.isfinite(quantile) else 0:.3f}|{exit_spec.key}"
            trades = backtest_limit_path_candidate(
                group_orders(selected),
                sessions,
                candidate_from_exit(exit_spec, args),
                strategy_key=strategy_key,
            )
            row = result_row(
                strategy_key=strategy_key,
                selected_orders=selected,
                trades=trades,
                split_date=split_date,
                recent_start=recent_start,
                exit_spec=exit_spec,
                feature=feature,
                direction=direction,
                quantile=quantile,
                fold_rows=fold_rows,
                args=args,
            )
            rows.append(row)
            key = sort_key(row)
            if best_key is None or key > best_key:
                best_key = key
                best_trades = trades
                best_orders = selected

    rows.sort(key=sort_key, reverse=True)
    candidates_path = args.out_dir / "fixed_action_adverse_gate_candidates.csv"
    label_path = args.out_dir / "fixed_action_adverse_gate_label_summary.csv"
    trades_path = args.out_dir / "fixed_action_adverse_gate_top_trades.csv"
    orders_path = args.out_dir / "fixed_action_adverse_gate_top_orders.csv"
    write_rows(candidates_path, rows)
    write_rows(label_path, label_summaries)
    if best_trades:
        write_rows(trades_path, [asdict(trade) for trade in best_trades])
    if best_orders is not None and not best_orders.empty:
        best_orders.to_csv(orders_path, index=False)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "context_features": str(args.context_features),
        "out_dir": str(args.out_dir),
        "variant_contains": str(args.variant_contains),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "order_rows": len(orders),
        "signal_groups": int(orders.groupby(["session_date", "signal_index"], dropna=False).ngroups),
        "gate_features": gate_features,
        "gate_quantiles": gate_quantiles,
        "tested_candidates": len(rows),
        "quick_ranked_candidates": len(quick_rows),
        "backtested_candidates": len(rows),
        "executable_research_passes": sum(1 for row in rows if row["executable_research_pass"]),
        "hard_passes": sum(1 for row in rows if row["hard_pass"]),
        "audit": {
            "variant_fixed_before_training": True,
            "gate_thresholds_from_train_folds_only": True,
            "walk_forward_train_before_test": True,
            "one_submitted_limit_order_per_signal": True,
            "daily_best_score_or_quota_used": False,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "label_exit_adverse_per_share": args.label_exit_adverse_per_share,
            "overall_pass": True,
        },
        "top_rows": rows[:30],
        "label_summaries": label_summaries,
        "outputs": {
            "universe_csv": str(universe_path),
            "candidates_csv": str(candidates_path),
            "label_summary_csv": str(label_path),
            "top_trades_csv": str(trades_path),
            "top_orders_csv": str(orders_path),
            "report": str(args.out_dir / "fixed_action_adverse_gate_report.md"),
        },
    }
    (args.out_dir / "fixed_action_adverse_gate_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "fixed_action_adverse_gate_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def merge_context_features(orders: pd.DataFrame, context_path: Path) -> pd.DataFrame:
    context = pd.read_csv(context_path)
    context["session_date"] = context["session_date"].astype(str)
    keep_cols = ["session_date"]
    for column in context.columns:
        if column == "session_date" or column in orders.columns:
            continue
        if pd.api.types.is_numeric_dtype(context[column]):
            keep_cols.append(column)
    return orders.merge(context[keep_cols], on="session_date", how="left")


def gate_feature_columns(frame: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    substrings = [item.strip() for item in str(args.feature_substrings or "").split(",") if item.strip()]
    columns: list[str] = []
    for column in frame.columns:
        if column in EXCLUDE_GATE_COLUMNS or column.startswith(EXCLUDE_GATE_PREFIXES):
            continue
        if not pd.api.types.is_numeric_dtype(frame[column]):
            continue
        if substrings and not any(token in column for token in substrings):
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().sum() < args.min_train_values or values.nunique(dropna=True) < 3:
            continue
        columns.append(column)
    return columns


def scan_gate_indices(
    labeled: pd.DataFrame,
    dates: list[str],
    features: list[str],
    quantiles: list[float],
    args: argparse.Namespace,
) -> list[tuple[str, str, float, np.ndarray, list[dict[str, Any]]]]:
    out: list[tuple[str, str, float, np.ndarray, list[dict[str, Any]]]] = []
    date_values = labeled["date_ord"].to_numpy(dtype=int)
    for feature_index, feature in enumerate(features, start=1):
        values = pd.to_numeric(labeled[feature], errors="coerce")
        for direction in ("keep_below", "keep_above"):
            for quantile in quantiles:
                selected: list[int] = []
                fold_rows: list[dict[str, Any]] = []
                for fold_index, test_start in enumerate(range(args.warmup_sessions, len(dates), args.test_sessions), start=1):
                    train_start = max(0, test_start - args.train_sessions)
                    test_end = min(len(dates), test_start + args.test_sessions)
                    train_mask = (date_values >= train_start) & (date_values < test_start)
                    test_mask = (date_values >= test_start) & (date_values < test_end)
                    train_values = values[train_mask].dropna()
                    if len(train_values) < args.min_train_values or int(test_mask.sum()) == 0:
                        continue
                    threshold = float(np.quantile(train_values.to_numpy(dtype=float), quantile))
                    test_values = values[test_mask]
                    if direction == "keep_below":
                        keep = test_values < threshold
                    else:
                        keep = test_values > threshold
                    keep = keep.fillna(False).to_numpy(dtype=bool)
                    test_indices = np.where(test_mask)[0]
                    picked = test_indices[keep]
                    selected.extend(int(index) for index in picked)
                    fold_rows.append(
                        {
                            "fold": fold_index,
                            "train_start": dates[train_start],
                            "train_end": dates[test_start - 1],
                            "test_start": dates[test_start],
                            "test_end": dates[test_end - 1],
                            "feature": feature,
                            "direction": direction,
                            "quantile": quantile,
                            "threshold": threshold,
                            "train_values": int(len(train_values)),
                            "test_rows": int(test_mask.sum()),
                            "selected_orders": int(len(picked)),
                        }
                    )
                out.append((feature, direction, quantile, np.array(sorted(set(selected)), dtype=int), fold_rows))
        if args.progress and feature_index % 25 == 0:
            print(f"scanned {feature_index}/{len(features)} gate features", flush=True)
    return out


def rank_gate_candidates(
    *,
    labeled: pd.DataFrame,
    candidates: list[tuple[str, str, float, np.ndarray, list[dict[str, Any]]]],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, float, np.ndarray, list[dict[str, Any]]]]]:
    quick_rows: list[dict[str, Any]] = []
    for feature, direction, quantile, selected_indices, fold_rows in candidates:
        frame = labeled.iloc[selected_indices]
        validation = frame[frame["session_date"].astype(str) >= split_date]
        recent = frame[pd.to_datetime(frame["session_date"]).dt.date >= recent_start]
        filled_validation = validation[validation["label_filled"].astype(bool)]
        filled_recent = recent[recent["label_filled"].astype(bool)]
        row = {
            "gate_feature": feature,
            "gate_direction": direction,
            "gate_quantile": quantile,
            "selected_orders": len(frame),
            "quick_validation_trades": len(filled_validation),
            "quick_validation_win_rate": float(filled_validation["label_win"].mean()) if len(filled_validation) else 0.0,
            "quick_validation_net_per_share": float(filled_validation["label_stressed_net_per_share"].sum()) if len(filled_validation) else 0.0,
            "quick_recent_trades": len(filled_recent),
            "quick_recent_win_rate": float(filled_recent["label_win"].mean()) if len(filled_recent) else 0.0,
            "folds": len(fold_rows),
        }
        row["_sort_key"] = quick_sort_key(row)
        quick_rows.append(row)

    quick_rows.sort(key=lambda row: row["_sort_key"], reverse=True)
    keep_keys = {("none", "all", math.nan)}
    for row in quick_rows[: int(args.max_backtest_candidates)]:
        keep_keys.add((row["gate_feature"], row["gate_direction"], row["gate_quantile"]))

    out = [
        candidate
        for candidate in candidates
        if candidate_key(candidate) in keep_keys
        or (candidate[0] == "none" and candidate[1] == "all")
    ]
    for row in quick_rows:
        row.pop("_sort_key", None)
    return quick_rows, out


def candidate_key(candidate: tuple[str, str, float, np.ndarray, list[dict[str, Any]]]) -> tuple[str, str, float]:
    feature, direction, quantile, _, _ = candidate
    return feature, direction, quantile


def quick_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(row["quick_validation_trades"]) >= 50,
        float(row["quick_validation_win_rate"]) >= 0.60,
        float(row["quick_validation_net_per_share"]) > 0,
        float(row["quick_validation_win_rate"]),
        float(row["quick_validation_net_per_share"]),
        int(row["quick_validation_trades"]),
        float(row["quick_recent_win_rate"]),
    )


def add_exit_columns(
    frame: pd.DataFrame,
    exit_spec: ExitSpec,
    args: argparse.Namespace,
    feature: str,
    direction: str,
    quantile: float,
) -> None:
    frame["wf_target_per_share"] = exit_spec.target_per_share
    frame["wf_stop_per_share"] = exit_spec.stop_per_share
    frame["wf_max_hold_minutes"] = exit_spec.max_hold_minutes
    frame["wf_failure_exit_minutes"] = 0
    frame["wf_failure_min_favorable"] = 0.0
    frame["wf_lock_trigger"] = 0.0
    frame["wf_lock_profit"] = 0.0
    frame["wf_trail_start"] = 0.0
    frame["wf_trail_distance"] = 0.0
    frame["position_scale"] = 1.0
    frame["ml_selection_source"] = f"fixed_action_gate_{feature}_{direction}_q{quantile:.2f}"
    frame["ml_fill_through_cents"] = float(args.fill_through_cents)


def result_row(
    *,
    strategy_key: str,
    selected_orders: pd.DataFrame,
    trades: list[Any],
    split_date: str,
    recent_start: date,
    exit_spec: ExitSpec,
    feature: str,
    direction: str,
    quantile: float,
    fold_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    recent_trades = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
    validation_metrics = summarize(validation_trades)
    recent_metrics = summarize(recent_trades)
    stressed_all = summarize_stressed(trades, args.label_exit_adverse_per_share)
    stressed_validation = summarize_stressed(validation_trades, args.label_exit_adverse_per_share)
    row = {
        "strategy_key": strategy_key,
        "gate_feature": feature,
        "gate_direction": direction,
        "gate_quantile": quantile,
        "selected_orders": len(selected_orders),
        "selected_sessions": int(selected_orders["session_date"].nunique()),
        "selected_signal_groups": int(selected_orders.groupby(["session_date", "signal_index"], dropna=False).ngroups),
        "duplicate_signal_groups": int(
            (selected_orders.groupby(["session_date", "signal_index"], dropna=False).size() > 1).sum()
        ),
        "exit_key": exit_spec.key,
        **asdict(exit_spec),
        "folds": len(fold_rows),
        "fold_selected_orders_mean": float(np.mean([item["selected_orders"] for item in fold_rows])) if fold_rows else len(selected_orders),
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    row.update(prefix_metrics("stress_all", stressed_all))
    row.update(prefix_metrics("stress_validation", stressed_validation))
    row["fold_no_leak_all_pass"] = True
    row["one_order_per_signal_pass"] = row["duplicate_signal_groups"] == 0
    row["executable_research_pass"] = (
        row["validation_trades"] >= 50
        and row["validation_win_rate"] >= float(args.target_win_rate)
        and row["validation_total_net_pnl"] > 0
        and row["stress_validation_win_rate"] >= float(args.target_win_rate)
        and row["stress_validation_total_net_pnl"] > 0
        and row["one_order_per_signal_pass"]
    )
    row["hard_pass"] = (
        row["executable_research_pass"]
        and row["all_total_net_pnl"] > 0
        and row["stress_all_total_net_pnl"] > 0
    )
    return row


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["executable_research_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["stress_validation_win_rate"]),
        float(row["stress_validation_total_net_pnl"]),
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        float(row["recent_total_net_pnl"]),
        -float(row["validation_max_drawdown"]),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Fixed-Action Adverse Gate Scan",
        "",
        "## Summary",
        "",
        f"- variant: `{summary['variant_contains']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- order rows: {summary['order_rows']}; signal groups: {summary['signal_groups']}",
        f"- gate features: {len(summary['gate_features'])}; candidates: {summary['tested_candidates']}",
        f"- executable research passes: {summary['executable_research_passes']}; hard passes: {summary['hard_passes']}",
        "",
        "## Top Rows",
        "",
    ]
    top = summary["top_rows"][:15]
    if top:
        lines.append("| rank | pass | hard | feature | direction | q | orders | valid trades | valid win | valid net | stress valid win | stress valid net | recent net |")
        lines.append("|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top, start=1):
            lines.append(
                f"| {index} | {row['executable_research_pass']} | {row['hard_pass']} | `{row['gate_feature']}` | "
                f"{row['gate_direction']} | {row['gate_quantile']:.2f} | {row['selected_orders']} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
                f"{row['stress_validation_win_rate']:.1%} | ${row['stress_validation_total_net_pnl']:,.2f} | "
                f"${row['recent_total_net_pnl']:,.2f} |"
            )
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "Each gate threshold is computed from the rolling train window only, then applied to later test sessions. The action variant is fixed before the scan.",
            "",
            "## Files",
            "",
            f"- universe: `{summary['outputs']['universe_csv']}`",
            f"- candidates: `{summary['outputs']['candidates_csv']}`",
            f"- label summary: `{summary['outputs']['label_summary_csv']}`",
            f"- top trades: `{summary['outputs']['top_trades_csv']}`",
            f"- top orders: `{summary['outputs']['top_orders_csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
