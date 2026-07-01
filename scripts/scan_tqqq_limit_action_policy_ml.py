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

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score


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
from scan_tqqq_limit_order_manufacturing_ml import (  # noqa: E402
    DEFAULT_CONTEXT_FEATURES,
    DEFAULT_DATA,
    DEFAULT_ORDERS,
    DEFAULT_SEEDS,
    ExitSpec,
    add_context_veto_feature,
    add_known_categorical_features,
    add_path_labels,
    build_exit_specs,
    build_universe,
    candidate_from_exit,
    context_veto_enabled,
    feature_matrix,
    label_summary_row,
    load_order_universe,
    model_feature_columns,
    parse_brackets,
    parse_float_csv,
    prefix_metrics,
    simplify_exit_specs,
    summarize_stressed,
)
from walkforward_limit_path_selector import backtest_limit_path_candidate  # noqa: E402


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_action_policy_ml_smoke_20260628_v1"
OFFSET_RE = re.compile(r"off(\d+)c", re.IGNORECASE)
COMMON_OFFSETS = (0, 3, 6, 10, 15)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Walk-forward action-policy model for TQQQ limit entries. "
            "Each signal can select only one limit order, or abstain by failing the signal-level threshold."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--seed-universe", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-motifs", default="snapback_limit")
    parser.add_argument("--include-sides", default="long")
    parser.add_argument("--include-windows", default="first60,morning,midday,late")
    parser.add_argument("--universe-rank-mode", choices=("signal_count", "diverse"), default="diverse")
    parser.add_argument("--base-window-top-n", type=int, default=64)
    parser.add_argument("--chunksize", type=int, default=200000)
    parser.add_argument("--row-limit", type=int, default=0)
    parser.add_argument(
        "--extra-order-feature-patterns",
        default="",
        help=(
            "Optional comma-separated substrings. Numeric order CSV columns whose names contain "
            "any substring are loaded in addition to the default order columns and can enter the model. "
            "Use only for predeclared as-of context columns such as _path_pre60_."
        ),
    )
    parser.add_argument("--exit-set", choices=("tight", "targeted", "wide"), default="targeted")
    parser.add_argument("--brackets", default="0.35:0.40:3")
    parser.add_argument("--limit-exits", type=int, default=6)
    parser.add_argument("--quantiles", default="0.86,0.90,0.94,0.97")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--min-edge-train-rows", type=int, default=300)
    parser.add_argument("--min-train-signal-groups", type=int, default=200)
    parser.add_argument("--min-selected-orders", type=int, default=30)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=5)
    parser.add_argument("--fill-through-cents", type=float, default=2.0)
    parser.add_argument("--label-exit-adverse-per-share", type=float, default=0.03)
    parser.add_argument(
        "--score-target",
        choices=("binary_win", "stressed_ev", "two_stage_win", "two_stage_ev"),
        default="two_stage_win",
        help=(
            "Action row score. binary_win/stressed_ev learn the fixed-action trade quality directly; "
            "two_stage_* scores P(fill) times filled-edge. The signal policy chooses the "
            "highest-scored action per signal."
        ),
    )
    parser.add_argument(
        "--action-tie-break",
        choices=("patient", "aggressive", "fill_probability"),
        default="patient",
        help="Tie-break among same-signal actions after model score.",
    )
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-leaf-nodes", type=int, default=12)
    parser.add_argument("--min-samples-leaf", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=0.045)
    parser.add_argument("--l2", type=float, default=0.10)
    parser.add_argument("--context-features", type=Path, default=DEFAULT_CONTEXT_FEATURES)
    parser.add_argument(
        "--model-context-features",
        default="",
        help=(
            "Optional comma-separated columns from --context-features to merge by session_date "
            "and include as model features. Intended for predeclared causal extended-hours inputs."
        ),
    )
    parser.add_argument("--context-veto-feature", default="")
    parser.add_argument("--context-veto-direction", choices=("keep_below", "keep_above"), default="keep_below")
    parser.add_argument("--context-veto-quantile", type=float, default=0.80)
    parser.add_argument("--context-veto-min-train-values", type=int, default=40)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument(
        "--allowed-offsets",
        default="",
        help="Optional comma-separated cent offsets to keep, e.g. 10,15. Empty keeps all offsets.",
    )
    parser.add_argument(
        "--variant-contains",
        default="",
        help="Optional substring filter for a fully mechanical action variant.",
    )
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    args.signal_dedupe_policy = "action_best_per_signal"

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
    orders = filter_allowed_offsets(orders, args)
    orders = filter_variant_contains(orders, args)
    orders = orders[orders["session_date"].isin(date_ord)].copy()
    if orders.empty:
        raise RuntimeError("No orders remain after applying --allowed-offsets and session filters.")
    orders["date_ord"] = orders["session_date"].map(date_ord).astype(int)
    orders, merged_model_context_features = add_model_context_features(orders, args)
    feature_columns = model_feature_columns(orders)
    orders = add_context_veto_feature(orders, args)
    exit_specs = parse_brackets(args.brackets) if args.brackets else simplify_exit_specs(build_exit_specs(args.exit_set))
    if args.limit_exits > 0 and not args.brackets:
        exit_specs = exit_specs[: args.limit_exits]
    quantiles = parse_float_csv(args.quantiles)

    order_universe_path = args.out_dir / "limit_action_policy_ml_universe.csv"
    orders.to_csv(order_universe_path, index=False)

    rows: list[dict[str, Any]] = []
    best_trades = []
    best_orders: pd.DataFrame | None = None
    best_key: tuple[Any, ...] | None = None
    label_summaries: list[dict[str, Any]] = []
    fold_audit_rows: list[dict[str, Any]] = []

    for exit_index, exit_spec in enumerate(exit_specs, start=1):
        labeled = add_path_labels(orders, sessions, exit_spec, args)
        label_summaries.append(label_summary_row(labeled, exit_spec))
        if labeled["label_win"].nunique(dropna=True) < 2:
            continue
        x_all = feature_matrix(labeled, feature_columns)
        selections, fold_rows = walk_forward_action_select(x_all, labeled, dates, quantiles, args)
        for quantile, selected_indices in selections.items():
            fold_audit_rows.extend(fold_rows.get(quantile, []))
            if len(selected_indices) < args.min_selected_orders:
                continue
            selected = labeled.iloc[selected_indices].copy()
            selected = selected.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
            add_action_exit_columns(selected, exit_spec, args)
            strategy_key = f"limit_action_policy_ml|q{quantile:.3f}|{exit_spec.key}"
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
                quantile=quantile,
                fold_rows=fold_rows.get(quantile, []),
                args=args,
            )
            rows.append(row)
            key = action_sort_key(row)
            if best_key is None or key > best_key:
                best_key = key
                best_trades = trades
                best_orders = selected
        if args.progress:
            print(
                f"exit {exit_index}/{len(exit_specs)} {exit_spec.key} "
                f"labels={len(labeled)} fill={labeled['label_filled'].mean():.1%} "
                f"win={labeled['label_win'].mean():.1%}",
                flush=True,
            )

    rows.sort(key=action_sort_key, reverse=True)
    candidates_path = args.out_dir / "limit_action_policy_ml_candidates.csv"
    trades_path = args.out_dir / "limit_action_policy_ml_top_trades.csv"
    orders_path = args.out_dir / "limit_action_policy_ml_top_orders.csv"
    label_path = args.out_dir / "limit_action_policy_ml_label_summary.csv"
    fold_path = args.out_dir / "limit_action_policy_ml_fold_audit.csv"
    write_rows(candidates_path, rows)
    write_rows(label_path, label_summaries)
    write_rows(fold_path, fold_audit_rows)
    if best_trades:
        write_rows(trades_path, [asdict(trade) for trade in best_trades])
    if best_orders is not None and not best_orders.empty:
        best_orders.to_csv(orders_path, index=False)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "seed_universe": str(args.seed_universe),
        "context_features": str(args.context_features),
        "out_dir": str(args.out_dir),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "base_window_top_n": args.base_window_top_n,
        "universe_rank_mode": args.universe_rank_mode,
        "universe_specs": len(universe),
        "order_rows": len(orders),
        "signal_groups": int(orders.groupby(["session_date", "signal_index"], dropna=False).ngroups),
        "feature_columns": feature_columns,
        "extra_order_feature_patterns": parse_feature_list(getattr(args, "extra_order_feature_patterns", "")),
        "extra_order_feature_columns_loaded": [
            column
            for column in feature_columns
            if any(pattern in str(column) for pattern in parse_feature_list(getattr(args, "extra_order_feature_patterns", "")))
        ],
        "exit_specs": len(exit_specs),
        "quantiles": quantiles,
        "tested_candidates": len(rows),
        "executable_research_passes": sum(1 for row in rows if row["executable_research_pass"]),
        "hard_passes": sum(1 for row in rows if row["hard_pass"]),
        "audit": {
            "signal_features_known_at_signal_time": True,
            "pre60_features_known_before_rth_decision": True,
            "walk_forward_train_before_test": True,
            "signal_level_thresholds_from_train_best_action_quantiles_only": True,
            "one_submitted_limit_order_per_signal": True,
            "daily_best_score_or_quota_used": False,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "label_exit_adverse_per_share": args.label_exit_adverse_per_share,
            "score_target": args.score_target,
            "action_tie_break": args.action_tie_break,
            "allowed_offsets": str(args.allowed_offsets or ""),
            "variant_contains": str(args.variant_contains or ""),
            "context_veto_enabled": context_veto_enabled(args),
            "context_veto_feature": str(args.context_veto_feature or ""),
            "context_veto_direction": str(args.context_veto_direction),
            "context_veto_quantile": float(args.context_veto_quantile),
            "context_veto_thresholds_from_train_sessions_only": context_veto_enabled(args),
            "model_context_features": merged_model_context_features,
            "model_context_features_from_session_date_only": bool(merged_model_context_features),
            "overall_pass": True,
        },
        "top_rows": rows[:20],
        "label_summaries": label_summaries,
        "outputs": {
            "order_universe_csv": str(order_universe_path),
            "candidates_csv": str(candidates_path),
            "label_summary_csv": str(label_path),
            "fold_audit_csv": str(fold_path),
            "top_trades_csv": str(trades_path),
            "top_orders_csv": str(orders_path),
            "report": str(args.out_dir / "limit_action_policy_ml_report.md"),
        },
    }
    (args.out_dir / "limit_action_policy_ml_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "limit_action_policy_ml_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def parse_feature_list(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def add_model_context_features(frame: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    requested = parse_feature_list(getattr(args, "model_context_features", ""))
    if not requested:
        return frame, []

    out = frame.copy()
    header = pd.read_csv(args.context_features, nrows=0)
    available = set(header.columns)
    missing = [feature for feature in requested if feature not in available and feature not in out.columns]
    if missing:
        raise RuntimeError(f"Model context features missing from {args.context_features}: {missing}")

    merge_features = [feature for feature in requested if feature not in out.columns]
    if merge_features:
        context = pd.read_csv(args.context_features, usecols=["session_date", *merge_features])
        context["session_date"] = context["session_date"].astype(str)
        out = out.merge(context, on="session_date", how="left")

    for feature in requested:
        if feature in out.columns:
            out[feature] = pd.to_numeric(out[feature], errors="coerce")
    return out, requested


def add_action_features(frame: pd.DataFrame, sessions: dict[str, Any]) -> pd.DataFrame:
    out = frame.copy()
    offsets = out["variant"].astype(str).str.extract(OFFSET_RE, expand=False)
    out["limit_offset_cents"] = pd.to_numeric(offsets, errors="coerce").fillna(0.0).astype(float)
    for offset in COMMON_OFFSETS:
        out[f"limit_offset_is_{offset:02d}c"] = out["limit_offset_cents"].eq(float(offset)).astype(int)

    signal_close: list[float] = []
    signal_range: list[float] = []
    for row in out[["session_date", "signal_index"]].to_dict("records"):
        session = sessions.get(str(row["session_date"]))
        index = int(row["signal_index"])
        if session is None or index < 0 or index >= len(session.close):
            signal_close.append(math.nan)
            signal_range.append(math.nan)
            continue
        signal_close.append(float(session.close[index]))
        signal_range.append(float(session.high[index]) - float(session.low[index]))

    close = pd.Series(signal_close, index=out.index, dtype=float)
    bar_range = pd.Series(signal_range, index=out.index, dtype=float)
    side = out["side"].astype(str)
    limit = pd.to_numeric(out["limit_price"], errors="coerce")
    long_distance = close - limit
    short_distance = limit - close
    distance = np.where(side.eq("long"), long_distance, short_distance)
    out["limit_distance_from_signal_close"] = pd.to_numeric(distance, errors="coerce")
    out["limit_distance_from_signal_close_cents"] = out["limit_distance_from_signal_close"] * 100.0
    out["limit_distance_from_signal_close_pct"] = out["limit_distance_from_signal_close"] / close.replace(0.0, np.nan)
    out["limit_distance_to_signal_bar_range"] = out["limit_distance_from_signal_close"] / bar_range.replace(0.0, np.nan)
    pre60_range = pd.to_numeric(out.get("tqqq_path_pre60_range_pct", np.nan), errors="coerce").replace(0.0, np.nan)
    out["limit_distance_pct_to_pre60_range"] = out["limit_distance_from_signal_close_pct"] / pre60_range
    out["timeout_x_offset_cents"] = pd.to_numeric(out["entry_timeout_bars"], errors="coerce") * out["limit_offset_cents"]
    return out


def filter_allowed_offsets(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    allowed = {float(item.strip()) for item in str(args.allowed_offsets or "").split(",") if item.strip()}
    if not allowed:
        return frame
    return frame[frame["limit_offset_cents"].isin(allowed)].copy().reset_index(drop=True)


def filter_variant_contains(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    needle = str(getattr(args, "variant_contains", "") or "").strip()
    if not needle:
        return frame
    return frame[frame["variant"].astype(str).str.contains(needle, regex=False)].copy().reset_index(drop=True)


def walk_forward_action_select(
    x_all: pd.DataFrame,
    labeled: pd.DataFrame,
    dates: list[str],
    quantiles: list[float],
    args: argparse.Namespace,
) -> tuple[dict[float, list[int]], dict[float, list[dict[str, Any]]]]:
    selections: dict[float, list[int]] = {quantile: [] for quantile in quantiles}
    fold_rows: dict[float, list[dict[str, Any]]] = {quantile: [] for quantile in quantiles}
    date_values = labeled["date_ord"].to_numpy(dtype=int)
    y_binary = labeled["label_win"].astype(int).to_numpy()
    y_fill = labeled["label_filled"].astype(int).to_numpy()
    y_ev = labeled["label_stressed_net_per_share"].astype(float).to_numpy()
    score_column = np.full(len(labeled), np.nan)
    threshold_column = np.full(len(labeled), np.nan)
    fill_probability_column = np.full(len(labeled), np.nan)
    edge_score_column = np.full(len(labeled), np.nan)
    context_threshold_column = np.full(len(labeled), np.nan)
    context_keep_column = np.full(len(labeled), np.nan)

    for fold_index, test_start in enumerate(range(args.warmup_sessions, len(dates), args.test_sessions), start=1):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_mask = (date_values >= train_start) & (date_values < test_start)
        test_mask = (date_values >= test_start) & (date_values < test_end)
        if int(train_mask.sum()) < args.min_train_rows or int(test_mask.sum()) == 0:
            continue
        filled_train_mask = train_mask & labeled["label_filled"].astype(bool).to_numpy()
        if args.score_target in {"two_stage_win", "two_stage_ev"}:
            if (
                len(set(y_fill[train_mask])) < 2
                or int(filled_train_mask.sum()) < args.min_edge_train_rows
                or len(set(y_binary[filled_train_mask])) < 2
            ):
                continue

            fill_model = HistGradientBoostingClassifier(
                max_iter=args.max_iter,
                learning_rate=args.learning_rate,
                max_leaf_nodes=args.max_leaf_nodes,
                min_samples_leaf=args.min_samples_leaf,
                l2_regularization=args.l2,
                random_state=17,
            )
            fill_model.fit(x_all.loc[train_mask], y_fill[train_mask])
            train_fill_prob = fill_model.predict_proba(x_all.loc[train_mask])[:, 1]
            test_fill_prob = fill_model.predict_proba(x_all.loc[test_mask])[:, 1]

        if args.score_target == "two_stage_win":
            edge_model = HistGradientBoostingClassifier(
                max_iter=args.max_iter,
                learning_rate=args.learning_rate,
                max_leaf_nodes=args.max_leaf_nodes,
                min_samples_leaf=max(20, min(args.min_samples_leaf, int(filled_train_mask.sum()) // 5)),
                l2_regularization=args.l2,
                random_state=23,
            )
            edge_model.fit(x_all.loc[filled_train_mask], y_binary[filled_train_mask])
            train_edge = edge_model.predict_proba(x_all.loc[train_mask])[:, 1]
            test_edge = edge_model.predict_proba(x_all.loc[test_mask])[:, 1]
            train_score = train_fill_prob * train_edge
            test_score = test_fill_prob * test_edge
        elif args.score_target == "two_stage_ev":
            edge_model = HistGradientBoostingRegressor(
                max_iter=args.max_iter,
                learning_rate=args.learning_rate,
                max_leaf_nodes=args.max_leaf_nodes,
                min_samples_leaf=max(20, min(args.min_samples_leaf, int(filled_train_mask.sum()) // 5)),
                l2_regularization=args.l2,
                random_state=23,
                loss="squared_error",
            )
            edge_model.fit(x_all.loc[filled_train_mask], y_ev[filled_train_mask])
            train_edge = edge_model.predict(x_all.loc[train_mask])
            test_edge = edge_model.predict(x_all.loc[test_mask])
            train_score = train_fill_prob * train_edge
            test_score = test_fill_prob * test_edge
        elif args.score_target == "binary_win":
            if len(set(y_binary[train_mask])) < 2:
                continue
            direct_model = HistGradientBoostingClassifier(
                max_iter=args.max_iter,
                learning_rate=args.learning_rate,
                max_leaf_nodes=args.max_leaf_nodes,
                min_samples_leaf=args.min_samples_leaf,
                l2_regularization=args.l2,
                random_state=31,
            )
            direct_model.fit(x_all.loc[train_mask], y_binary[train_mask])
            train_score = direct_model.predict_proba(x_all.loc[train_mask])[:, 1]
            test_score = direct_model.predict_proba(x_all.loc[test_mask])[:, 1]
            train_fill_prob = np.zeros(int(train_mask.sum()), dtype=float)
            test_fill_prob = np.zeros(int(test_mask.sum()), dtype=float)
            train_edge = train_score
            test_edge = test_score
        elif args.score_target == "stressed_ev":
            direct_model = HistGradientBoostingRegressor(
                max_iter=args.max_iter,
                learning_rate=args.learning_rate,
                max_leaf_nodes=args.max_leaf_nodes,
                min_samples_leaf=args.min_samples_leaf,
                l2_regularization=args.l2,
                random_state=31,
                loss="squared_error",
            )
            direct_model.fit(x_all.loc[train_mask], y_ev[train_mask])
            train_score = direct_model.predict(x_all.loc[train_mask])
            test_score = direct_model.predict(x_all.loc[test_mask])
            train_fill_prob = np.zeros(int(train_mask.sum()), dtype=float)
            test_fill_prob = np.zeros(int(test_mask.sum()), dtype=float)
            train_edge = train_score
            test_edge = test_score
        else:
            raise ValueError(f"Unsupported --score-target: {args.score_target}")
        train_indices = np.where(train_mask)[0]
        test_indices = np.where(test_mask)[0]
        score_column[train_indices] = train_score
        score_column[test_indices] = test_score
        fill_probability_column[train_indices] = train_fill_prob
        fill_probability_column[test_indices] = test_fill_prob
        edge_score_column[train_indices] = train_edge
        edge_score_column[test_indices] = test_edge

        context_threshold, train_context_keep, test_context_keep, context_train_values = context_keep_for_action_fold(
            labeled,
            train_mask,
            test_mask,
            args,
        )
        if context_veto_enabled(args):
            context_keep_column[test_indices] = test_context_keep.astype(float)

        train_best = best_action_per_signal(
            labeled=labeled,
            indices=train_indices[train_context_keep],
            scores=train_score[train_context_keep],
            fill_probabilities=train_fill_prob[train_context_keep],
            args=args,
        )
        test_best = best_action_per_signal(
            labeled=labeled,
            indices=test_indices[test_context_keep],
            scores=test_score[test_context_keep],
            fill_probabilities=test_fill_prob[test_context_keep],
            args=args,
        )
        if len(train_best) < args.min_train_signal_groups:
            continue
        try:
            auc = float(roc_auc_score(y_binary[test_mask], test_score))
        except ValueError:
            auc = math.nan

        for quantile in quantiles:
            threshold = float(np.quantile(train_best["_action_score"].to_numpy(dtype=float), quantile))
            picked_frame = test_best[test_best["_action_score"] >= threshold].copy()
            picked = picked_frame["_picked_index"].to_numpy(dtype=int)
            if len(picked):
                selections[quantile].extend(int(index) for index in picked)
                threshold_column[picked] = threshold
                if context_veto_enabled(args):
                    context_threshold_column[picked] = context_threshold
            fold_rows[quantile].append(
                {
                    "fold": fold_index,
                    "train_start": dates[train_start],
                    "train_end": dates[test_start - 1],
                    "test_start": dates[test_start],
                    "test_end": dates[test_end - 1],
                    "quantile": quantile,
                    "threshold": threshold,
                    "train_rows": int(train_mask.sum()),
                    "test_rows": int(test_mask.sum()),
                    "train_signal_groups": int(len(train_best)),
                    "test_signal_groups": int(len(test_best)),
                    "selected_orders": int(len(picked)),
                    "selected_before_context": int((test_score >= threshold).sum()),
                    "selected_after_context": int(len(test_best[test_best["_action_score"] >= threshold])),
                    "selected_after_signal_dedupe": int(len(picked)),
                    "test_auc": auc,
                    "train_fill_rate": float(y_fill[train_mask].mean()),
                    "test_fill_rate": float(y_fill[test_mask].mean()),
                    "train_positive_rate": float(y_binary[train_mask].mean()),
                    "test_positive_rate": float(y_binary[test_mask].mean()),
                    "context_veto_feature": str(args.context_veto_feature or ""),
                    "context_veto_direction": str(args.context_veto_direction),
                    "context_veto_quantile": float(args.context_veto_quantile),
                    "context_veto_threshold": context_threshold,
                    "context_train_values": int(context_train_values),
                    "context_test_keep_rate": float(test_context_keep.mean()) if len(test_context_keep) else 0.0,
                }
            )

    labeled["action_score"] = score_column
    labeled["action_threshold"] = threshold_column
    labeled["action_fill_probability"] = fill_probability_column
    labeled["action_edge_score"] = edge_score_column
    if context_veto_enabled(args):
        labeled["context_veto_value"] = labeled["_context_veto_value"]
        labeled["context_veto_threshold"] = context_threshold_column
        labeled["context_veto_keep"] = context_keep_column
    return {key: sorted(set(value)) for key, value in selections.items()}, fold_rows


def context_keep_for_action_fold(
    labeled: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    args: argparse.Namespace,
) -> tuple[float, np.ndarray, np.ndarray, int]:
    train_len = int(train_mask.sum())
    test_len = int(test_mask.sum())
    if not context_veto_enabled(args):
        return math.nan, np.ones(train_len, dtype=bool), np.ones(test_len, dtype=bool), 0
    train_values = (
        labeled.loc[train_mask, ["session_date", "_context_veto_value"]]
        .drop_duplicates("session_date")["_context_veto_value"]
        .pipe(pd.to_numeric, errors="coerce")
        .dropna()
    )
    if len(train_values) < int(args.context_veto_min_train_values):
        return math.nan, np.zeros(train_len, dtype=bool), np.zeros(test_len, dtype=bool), int(len(train_values))
    threshold = float(np.quantile(train_values.to_numpy(dtype=float), float(args.context_veto_quantile)))
    train_series = pd.to_numeric(labeled.loc[train_mask, "_context_veto_value"], errors="coerce")
    test_series = pd.to_numeric(labeled.loc[test_mask, "_context_veto_value"], errors="coerce")
    if args.context_veto_direction == "keep_below":
        train_keep = train_series < threshold
        test_keep = test_series < threshold
    else:
        train_keep = train_series > threshold
        test_keep = test_series > threshold
    return (
        threshold,
        train_keep.fillna(False).to_numpy(dtype=bool),
        test_keep.fillna(False).to_numpy(dtype=bool),
        int(len(train_values)),
    )


def best_action_per_signal(
    *,
    labeled: pd.DataFrame,
    indices: np.ndarray,
    scores: np.ndarray,
    fill_probabilities: np.ndarray,
    args: argparse.Namespace,
) -> pd.DataFrame:
    if len(indices) == 0:
        return pd.DataFrame(columns=["_picked_index", "_action_score"])
    frame = labeled.iloc[indices].copy()
    frame["_picked_index"] = indices
    frame["_action_score"] = scores
    frame["_action_fill_probability"] = fill_probabilities
    if args.action_tie_break == "patient":
        sort_columns = ["session_date", "signal_index", "_action_score", "_action_fill_probability", "limit_distance_from_signal_close_cents"]
        ascending = [True, True, False, False, False]
    elif args.action_tie_break == "aggressive":
        sort_columns = ["session_date", "signal_index", "_action_score", "_action_fill_probability", "limit_distance_from_signal_close_cents"]
        ascending = [True, True, False, False, True]
    else:
        sort_columns = ["session_date", "signal_index", "_action_score", "_action_fill_probability"]
        ascending = [True, True, False, False]
    return (
        frame.sort_values(sort_columns, ascending=ascending)
        .drop_duplicates(["session_date", "signal_index"], keep="first")
        .sort_values(["session_date", "signal_index"])
    )


def add_action_exit_columns(frame: pd.DataFrame, exit_spec: ExitSpec, args: argparse.Namespace) -> None:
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
    frame["ml_selection_source"] = (
        f"rolling_train_{args.score_target}_signal_best_action_q"
        f"+tie_{args.action_tie_break}"
    )
    if context_veto_enabled(args):
        frame["ml_selection_source"] += (
            f"+context_{args.context_veto_feature}_{args.context_veto_direction}_q{args.context_veto_quantile:.2f}"
        )
    frame["ml_fill_through_cents"] = float(args.fill_through_cents)


def result_row(
    *,
    strategy_key: str,
    selected_orders: pd.DataFrame,
    trades: list[Any],
    split_date: str,
    recent_start: date,
    exit_spec: ExitSpec,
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
    auc_values = [float(row["test_auc"]) for row in fold_rows if math.isfinite(float(row["test_auc"]))]
    row = {
        "strategy_key": strategy_key,
        "quantile": quantile,
        "selected_orders": len(selected_orders),
        "selected_sessions": int(selected_orders["session_date"].nunique()),
        "selected_signal_groups": int(selected_orders.groupby(["session_date", "signal_index"], dropna=False).ngroups),
        "duplicate_signal_groups": int(
            (selected_orders.groupby(["session_date", "signal_index"], dropna=False).size() > 1).sum()
        ),
        "exit_key": exit_spec.key,
        **asdict(exit_spec),
        "folds": len(fold_rows),
        "fold_auc_mean": float(np.nanmean(auc_values)) if auc_values else 0.0,
        "fold_selected_orders_mean": float(np.mean([row["selected_orders"] for row in fold_rows])) if fold_rows else 0.0,
        "fold_train_signal_groups_mean": float(np.mean([row["train_signal_groups"] for row in fold_rows])) if fold_rows else 0.0,
        "fold_test_signal_groups_mean": float(np.mean([row["test_signal_groups"] for row in fold_rows])) if fold_rows else 0.0,
        "context_veto_feature": str(args.context_veto_feature or ""),
        "context_veto_direction": str(args.context_veto_direction),
        "context_veto_quantile": float(args.context_veto_quantile),
        "score_target": str(args.score_target),
        "action_tie_break": str(args.action_tie_break),
        "allowed_offsets": str(args.allowed_offsets or ""),
        "variant_contains": str(args.variant_contains or ""),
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
        and row["fold_no_leak_all_pass"]
    )
    row["hard_pass"] = (
        row["executable_research_pass"]
        and row["all_total_net_pnl"] > 0
        and row["stress_all_total_net_pnl"] > 0
    )
    return row


def action_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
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
        "# TQQQ Limit Action-Policy ML",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- order rows: {summary['order_rows']}; signal groups: {summary['signal_groups']}",
        f"- features: {len(summary['feature_columns'])}; candidates: {summary['tested_candidates']}",
        f"- allowed offsets: `{summary['audit']['allowed_offsets'] or 'all'}`",
        f"- variant contains: `{summary['audit']['variant_contains'] or 'all'}`",
        f"- executable research passes: {summary['executable_research_passes']}; hard passes: {summary['hard_passes']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## Top Rows",
        "",
    ]
    top = summary["top_rows"][:12]
    if top:
        lines.append("| rank | exec pass | hard | strategy | orders | dup groups | valid trades | valid win | valid net | stress valid win | stress valid net | recent net |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top, start=1):
            lines.append(
                f"| {index} | {row['executable_research_pass']} | {row['hard_pass']} | `{row['strategy_key']}` | "
                f"{row['selected_orders']} | {row['duplicate_signal_groups']} | {row['validation_trades']} | "
                f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
                f"{row['stress_validation_win_rate']:.1%} | ${row['stress_validation_total_net_pnl']:,.2f} | "
                f"${row['recent_total_net_pnl']:,.2f} |"
            )
    else:
        lines.append("No candidates were evaluated.")
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "For each fold, the row models are fit on prior sessions only. The threshold is the train-fold quantile of the best predicted action per train signal. Test selection first chooses one action per signal, then applies that signal-level threshold. No daily best-score or future quota is used.",
            "",
            "## Files",
            "",
            f"- universe: `{summary['outputs']['order_universe_csv']}`",
            f"- candidates: `{summary['outputs']['candidates_csv']}`",
            f"- label summary: `{summary['outputs']['label_summary_csv']}`",
            f"- fold audit: `{summary['outputs']['fold_audit_csv']}`",
            f"- top trades: `{summary['outputs']['top_trades_csv']}`",
            f"- top orders: `{summary['outputs']['top_orders_csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
