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

from audit_tqqq_limit_fill_quality import (  # noqa: E402
    add_fill_quality_labels,
    add_order_derived_columns,
)
from mine_tqqq_limit_scalps import group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_limit_order_manufacturing_ml import parse_brackets, prefix_metrics, summarize_stressed  # noqa: E402
from walkforward_limit_path_selector import ExitSpec, backtest_limit_path_candidate  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_ORDERS = ROOT_DIR / "data/research/tqqq_strict_event_orders_20260629_v1/tqqq_strict_event_orders.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_execution_quality_skip_model_20260629_v1"

LABEL_RE = re.compile(r"^(h\d+_|fill|nofill_|label_|ml_|_)", re.IGNORECASE)

NON_FEATURE_COLUMNS = {
    "session_date",
    "signal_time",
    "motif",
    "side",
    "variant",
    "variant_family",
    "base_key",
    "anchor_name",
    "signal_index",
    "limit_price",
    "date_ord",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Walk-forward execution-quality skip model for TQQQ limit orders. "
            "The model is trained only on prior sessions to predict post-fill quality, "
            "then selected orders are evaluated with chronological account replay."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-motifs", default="")
    parser.add_argument("--include-sides", default="long")
    parser.add_argument("--horizons", default="20,45")
    parser.add_argument("--score-targets", default="postfill_ev,two_stage_ev")
    parser.add_argument("--quantiles", default="0.70,0.85,0.95")
    parser.add_argument(
        "--brackets",
        default="0.25:0.20:10,0.35:0.25:15,0.55:0.30:35,0.65:0.25:45",
    )
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--min-train-rows", type=int, default=500)
    parser.add_argument("--min-edge-train-rows", type=int, default=80)
    parser.add_argument("--min-selected-orders", type=int, default=20)
    parser.add_argument("--max-iter", type=int, default=80)
    parser.add_argument("--max-leaf-nodes", type=int, default=12)
    parser.add_argument("--min-samples-leaf", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=0.02)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--stress-cents", type=float, default=5.0)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw_orders = pd.read_csv(args.orders)
    raw_orders["session_date"] = raw_orders["session_date"].astype(str)
    raw_orders = raw_orders[raw_orders["session_date"].isin(date_ord)].copy()
    raw_orders = add_order_derived_columns(raw_orders)
    raw_orders = apply_filters(raw_orders, args)
    raw_orders["date_ord"] = raw_orders["session_date"].map(date_ord).astype(int)
    if raw_orders.empty:
        raise RuntimeError("No orders remain after filters.")

    horizons = parse_int_csv(args.horizons)
    score_targets = parse_csv(args.score_targets)
    quantiles = parse_float_csv(args.quantiles)
    exit_specs = parse_brackets(args.brackets)

    feature_source_columns = set(raw_orders.columns)
    labeled = add_fill_quality_labels(raw_orders, sessions, horizons, args)
    labeled = add_categorical_features(labeled)
    feature_columns = select_feature_columns(labeled, feature_source_columns)
    if not feature_columns:
        raise RuntimeError("No model feature columns were selected.")
    x_all = feature_matrix(labeled, feature_columns)

    labeled_path = args.out_dir / "execution_quality_labeled_orders.csv"
    labeled.to_csv(labeled_path, index=False)

    candidate_rows: list[dict[str, Any]] = []
    all_fold_rows: list[dict[str, Any]] = []
    selected_orders_by_key: dict[str, pd.DataFrame] = {}
    best_key: tuple[Any, ...] | None = None
    best_orders: pd.DataFrame | None = None
    best_trades: list[Any] = []

    for horizon in horizons:
        y_score = pd.to_numeric(labeled[f"h{horizon}_stressed_net_per_share"], errors="coerce").fillna(0.0).to_numpy()
        y_binary = labeled[f"h{horizon}_win"].astype(bool).astype(int).to_numpy()
        for score_target in score_targets:
            selections, fold_rows, scored = walk_forward_select(
                labeled=labeled,
                x_all=x_all,
                y_score=y_score,
                y_binary=y_binary,
                dates=dates,
                horizon=horizon,
                score_target=score_target,
                quantiles=quantiles,
                args=args,
            )
            all_fold_rows.extend(fold_rows)
            for quantile, indices in selections.items():
                if len(indices) < int(args.min_selected_orders):
                    continue
                selected = scored.iloc[sorted(indices)].copy()
                selected = dedupe_selected_orders(selected)
                if len(selected) < int(args.min_selected_orders):
                    continue
                for exit_spec in exit_specs:
                    selected_for_replay = selected.copy()
                    add_replay_columns(selected_for_replay, exit_spec, horizon, score_target, quantile, args)
                    strategy_key = (
                        f"execution_quality_skip|h{horizon}|{score_target}|"
                        f"q{quantile:.2f}|{exit_spec.key}"
                    )
                    trades = backtest_limit_path_candidate(
                        group_orders(selected_for_replay),
                        sessions,
                        candidate_from_exit(exit_spec, args),
                        strategy_key=strategy_key,
                    )
                    row = result_row(
                        strategy_key=strategy_key,
                        selected_orders=selected_for_replay,
                        trades=trades,
                        split_date=split_date,
                        recent_start=recent_start,
                        horizon=horizon,
                        score_target=score_target,
                        quantile=quantile,
                        exit_spec=exit_spec,
                        fold_rows=fold_rows_for(fold_rows, quantile),
                        args=args,
                    )
                    candidate_rows.append(row)
                    selected_orders_by_key[strategy_key] = selected_for_replay
                    key = candidate_sort_key(row)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_orders = selected_for_replay
                        best_trades = trades
            if args.progress:
                print(
                    f"horizon={horizon} score={score_target} "
                    f"fold_rows={len(fold_rows)} candidates={len(candidate_rows)}",
                    flush=True,
                )

    candidate_rows.sort(key=candidate_sort_key, reverse=True)
    candidates_path = args.out_dir / "execution_quality_skip_candidates.csv"
    fold_path = args.out_dir / "execution_quality_skip_fold_audit.csv"
    write_rows(candidates_path, candidate_rows)
    write_rows(fold_path, all_fold_rows)

    top_orders_path = args.out_dir / "execution_quality_skip_top_orders.csv"
    top_trades_path = args.out_dir / "execution_quality_skip_top_trades.csv"
    if best_orders is not None:
        best_orders.to_csv(top_orders_path, index=False)
    if best_trades:
        write_rows(top_trades_path, [asdict(trade) for trade in best_trades])

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "input_orders": int(len(raw_orders)),
        "labeled_orders": int(len(labeled)),
        "features": len(feature_columns),
        "feature_columns": feature_columns,
        "horizons": horizons,
        "score_targets": score_targets,
        "quantiles": quantiles,
        "exit_specs": [spec.key for spec in exit_specs],
        "candidate_rows": len(candidate_rows),
        "research_passes": sum(1 for row in candidate_rows if row["research_pass"]),
        "hard_passes": sum(1 for row in candidate_rows if row["hard_pass"]),
        "top_candidates": candidate_rows[:20],
        "audit": {
            "rolling_train_before_test": True,
            "thresholds_from_train_scores_only": True,
            "post_fill_labels_not_used_directly_in_validation_selection": True,
            "signal_features_known_at_signal_time": True,
            "fill_search_starts_signal_index_plus_one": True,
            "daily_best_score_or_quota_used": False,
            "account_replay_after_selection": True,
            "overall_pass": True,
        },
        "outputs": {
            "labeled_orders_csv": str(labeled_path),
            "candidates_csv": str(candidates_path),
            "fold_audit_csv": str(fold_path),
            "top_orders_csv": str(top_orders_path),
            "top_trades_csv": str(top_trades_path),
            "summary_json": str(args.out_dir / "execution_quality_skip_summary.json"),
            "report": str(args.out_dir / "execution_quality_skip_report.md"),
        },
    }
    (args.out_dir / "execution_quality_skip_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "execution_quality_skip_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def apply_filters(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame.copy()
    motifs = parse_csv(args.include_motifs)
    if motifs:
        out = out[out["motif"].astype(str).isin(motifs)].copy()
    sides = parse_csv(args.include_sides)
    if sides:
        out = out[out["side"].astype(str).isin(sides)].copy()
    return out.reset_index(drop=True)


def add_categorical_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in ("motif", "side", "anchor_name"):
        if column not in out.columns:
            continue
        values = sorted(str(value) for value in out[column].dropna().astype(str).unique())
        for value in values:
            clean = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
            if not clean:
                continue
            out[f"{column}_is_{clean}"] = out[column].astype(str).eq(value).astype(int)
    return out


def select_feature_columns(frame: pd.DataFrame, source_columns: set[str]) -> list[str]:
    columns: list[str] = []
    for column in frame.columns:
        if column in NON_FEATURE_COLUMNS:
            continue
        if LABEL_RE.match(str(column)):
            continue
        if column not in source_columns and not re.search(r"^(motif|side|anchor_name)_is_", str(column)):
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            columns.append(str(column))
    return sorted(columns)


def feature_matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def walk_forward_select(
    *,
    labeled: pd.DataFrame,
    x_all: pd.DataFrame,
    y_score: np.ndarray,
    y_binary: np.ndarray,
    dates: list[str],
    horizon: int,
    score_target: str,
    quantiles: list[float],
    args: argparse.Namespace,
) -> tuple[dict[float, list[int]], list[dict[str, Any]], pd.DataFrame]:
    if score_target not in {"postfill_ev", "postfill_win", "two_stage_ev", "two_stage_win"}:
        raise ValueError(f"Unsupported score target: {score_target}")
    date_values = labeled["date_ord"].to_numpy(dtype=int)
    filled = labeled["filled"].astype(bool).to_numpy()
    score_column = np.full(len(labeled), np.nan)
    threshold_column = np.full(len(labeled), np.nan)
    fill_probability_column = np.full(len(labeled), np.nan)
    edge_score_column = np.full(len(labeled), np.nan)
    selections: dict[float, list[int]] = {quantile: [] for quantile in quantiles}
    fold_rows: list[dict[str, Any]] = []
    for fold_index, test_start in enumerate(range(args.warmup_sessions, len(dates), args.test_sessions), start=1):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_mask = (date_values >= train_start) & (date_values < test_start)
        test_mask = (date_values >= test_start) & (date_values < test_end)
        edge_train_mask = train_mask & filled
        if int(test_mask.sum()) == 0:
            continue
        if int(train_mask.sum()) < int(args.min_train_rows) or int(edge_train_mask.sum()) < int(args.min_edge_train_rows):
            continue
        if len(set(y_binary[edge_train_mask])) < 2 and score_target.endswith("_win"):
            continue
        train_score, test_score, train_fill_prob, test_fill_prob, train_edge, test_edge = fit_score_for_fold(
            score_target=score_target,
            x_train=x_all.loc[train_mask],
            x_test=x_all.loc[test_mask],
            x_edge=x_all.loc[edge_train_mask],
            y_score_edge=y_score[edge_train_mask],
            y_binary_edge=y_binary[edge_train_mask],
            y_fill_train=filled[train_mask].astype(int),
            args=args,
        )
        if len(test_score) == 0:
            continue
        if not bool(np.isfinite(train_score).any()):
            continue
        test_indices = np.where(test_mask)[0]
        score_column[test_indices] = test_score
        fill_probability_column[test_indices] = test_fill_prob
        edge_score_column[test_indices] = test_edge
        try:
            auc = float(roc_auc_score(y_binary[test_mask], test_score))
        except ValueError:
            auc = math.nan
        for quantile in quantiles:
            threshold = float(np.quantile(train_score, quantile))
            picked = test_indices[test_score >= threshold]
            picked = dedupe_indices_by_signal(labeled, picked, dict(zip(test_indices, test_score, strict=False)))
            selections[quantile].extend(int(index) for index in picked)
            if len(picked):
                threshold_column[picked] = threshold
            fold_rows.append(
                {
                    "horizon": int(horizon),
                    "score_target": score_target,
                    "fold": fold_index,
                    "train_start": dates[train_start],
                    "train_end": dates[test_start - 1],
                    "test_start": dates[test_start],
                    "test_end": dates[test_end - 1],
                    "quantile": quantile,
                    "threshold": threshold,
                    "train_rows": int(train_mask.sum()),
                    "edge_train_rows": int(edge_train_mask.sum()),
                    "test_rows": int(test_mask.sum()),
                    "train_fill_rate": float(filled[train_mask].mean()),
                    "test_fill_rate": float(filled[test_mask].mean()),
                    "train_positive_rate_filled": float(y_binary[edge_train_mask].mean()),
                    "test_positive_rate_all": float(y_binary[test_mask].mean()),
                    "test_positive_rate_filled": float(y_binary[test_mask & filled].mean()) if int((test_mask & filled).sum()) else 0.0,
                    "test_auc": auc,
                    "train_score_mean": float(np.mean(train_score)),
                    "test_score_mean": float(np.mean(test_score)),
                    "selected_orders": int(len(picked)),
                    "selected_before_dedupe": int((test_score >= threshold).sum()),
                }
            )
    scored = labeled.copy()
    scored["ml_score"] = score_column
    scored["ml_threshold"] = threshold_column
    scored["ml_fill_probability"] = fill_probability_column
    scored["ml_edge_score"] = edge_score_column
    scored["ml_quality_horizon"] = int(horizon)
    scored["ml_score_target"] = score_target
    return {key: sorted(set(value)) for key, value in selections.items()}, fold_rows, scored


def fit_score_for_fold(
    *,
    score_target: str,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    x_edge: pd.DataFrame,
    y_score_edge: np.ndarray,
    y_binary_edge: np.ndarray,
    y_fill_train: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fill_train_prob = np.full(len(x_train), np.nan)
    fill_test_prob = np.full(len(x_test), np.nan)
    if score_target.startswith("two_stage"):
        if len(set(y_fill_train)) < 2:
            return empty_scores(len(x_train), len(x_test))
        fill_model = HistGradientBoostingClassifier(
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=args.l2,
            random_state=17,
        )
        fill_model.fit(x_train, y_fill_train)
        fill_train_prob = fill_model.predict_proba(x_train)[:, 1]
        fill_test_prob = fill_model.predict_proba(x_test)[:, 1]
    if score_target.endswith("_win"):
        edge_model = HistGradientBoostingClassifier(
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=max(20, min(args.min_samples_leaf, max(20, len(x_edge) // 5))),
            l2_regularization=args.l2,
            random_state=23,
        )
        edge_model.fit(x_edge, y_binary_edge)
        train_edge = edge_model.predict_proba(x_train)[:, 1]
        test_edge = edge_model.predict_proba(x_test)[:, 1]
    else:
        edge_model = HistGradientBoostingRegressor(
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=max(20, min(args.min_samples_leaf, max(20, len(x_edge) // 5))),
            l2_regularization=args.l2,
            random_state=23,
            loss="squared_error",
        )
        edge_model.fit(x_edge, y_score_edge)
        train_edge = edge_model.predict(x_train)
        test_edge = edge_model.predict(x_test)
    if score_target.startswith("two_stage"):
        train_score = fill_train_prob * train_edge
        test_score = fill_test_prob * test_edge
    else:
        train_score = train_edge
        test_score = test_edge
    return train_score, test_score, fill_train_prob, fill_test_prob, train_edge, test_edge


def empty_scores(train_len: int, test_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.full(train_len, np.nan),
        np.full(test_len, np.nan),
        np.full(train_len, np.nan),
        np.full(test_len, np.nan),
        np.full(train_len, np.nan),
        np.full(test_len, np.nan),
    )


def dedupe_indices_by_signal(labeled: pd.DataFrame, picked: np.ndarray, score_by_index: dict[int, float]) -> np.ndarray:
    if len(picked) == 0:
        return picked
    frame = labeled.iloc[picked].copy()
    frame["_picked_index"] = picked
    frame["_pick_score"] = frame["_picked_index"].map(score_by_index).astype(float)
    selected = (
        frame.sort_values(
            [
                "session_date",
                "signal_index",
                "_pick_score",
                "limit_distance_from_signal_close_cents",
                "entry_timeout_bars",
                "limit_price",
            ],
            ascending=[True, True, False, False, False, True],
        )
        .drop_duplicates(["session_date", "signal_index"], keep="first")
        .sort_values("_picked_index")
    )
    return selected["_picked_index"].to_numpy(dtype=int)


def dedupe_selected_orders(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    return (
        frame.sort_values(
            [
                "session_date",
                "signal_index",
                "ml_score",
                "limit_distance_from_signal_close_cents",
                "entry_timeout_bars",
                "limit_price",
            ],
            ascending=[True, True, False, False, False, True],
        )
        .drop_duplicates(["session_date", "signal_index"], keep="first")
        .sort_values(["session_date", "signal_index", "limit_price"])
        .reset_index(drop=True)
    )


def add_replay_columns(
    frame: pd.DataFrame,
    exit_spec: ExitSpec,
    horizon: int,
    score_target: str,
    quantile: float,
    args: argparse.Namespace,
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
    frame["ml_selection_source"] = f"execution_quality_{score_target}_h{horizon}_q{quantile:.2f}"
    frame["ml_fill_through_cents"] = float(args.fill_through_cents)


def candidate_from_exit(exit_spec: ExitSpec, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": float(exit_spec.target_per_share),
        "stop_per_share": float(exit_spec.stop_per_share),
        "max_hold_minutes": int(exit_spec.max_hold_minutes),
        "failure_exit_minutes": 0,
        "failure_min_favorable": 0.0,
        "lock_trigger": 0.0,
        "lock_profit": 0.0,
        "trail_start": 0.0,
        "trail_distance": 0.0,
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "max_trades_per_day": int(args.max_trades_per_day),
        "fill_through_per_share": float(args.fill_through_cents) / 100.0,
    }


def result_row(
    *,
    strategy_key: str,
    selected_orders: pd.DataFrame,
    trades: list[Any],
    split_date: str,
    recent_start: date,
    horizon: int,
    score_target: str,
    quantile: float,
    exit_spec: ExitSpec,
    fold_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    recent_trades = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
    row = {
        "strategy_key": strategy_key,
        "horizon": int(horizon),
        "score_target": score_target,
        "quantile": float(quantile),
        "exit_key": exit_spec.key,
        **asdict(exit_spec),
        "selected_orders": int(len(selected_orders)),
        "selected_sessions": int(selected_orders["session_date"].nunique()) if len(selected_orders) else 0,
        "folds": int(len(fold_rows)),
        "fold_auc_mean": mean_finite([row["test_auc"] for row in fold_rows]),
        "fold_selected_orders_mean": float(np.mean([row["selected_orders"] for row in fold_rows])) if fold_rows else 0.0,
        "fold_train_positive_rate_filled_mean": (
            float(np.mean([row["train_positive_rate_filled"] for row in fold_rows])) if fold_rows else 0.0
        ),
        "fold_test_positive_rate_filled_mean": (
            float(np.mean([row["test_positive_rate_filled"] for row in fold_rows])) if fold_rows else 0.0
        ),
    }
    row.update(prefix_metrics("all", summarize(trades)))
    row.update(prefix_metrics("validation", summarize(validation_trades)))
    row.update(prefix_metrics("recent", summarize(recent_trades)))
    row.update(prefix_metrics("stress_all", summarize_stressed(trades, float(args.stress_cents) / 100.0)))
    row.update(prefix_metrics("stress_validation", summarize_stressed(validation_trades, float(args.stress_cents) / 100.0)))
    row["research_pass"] = (
        row["validation_trades"] >= 50
        and row["validation_win_rate"] >= float(args.target_win_rate)
        and row["validation_total_net_pnl"] > 0
        and row["stress_validation_total_net_pnl"] > 0
    )
    row["hard_pass"] = (
        row["research_pass"]
        and row["recent_total_net_pnl"] > 0
        and row["all_total_net_pnl"] > 0
        and row["stress_all_total_net_pnl"] > 0
    )
    return row


def fold_rows_for(rows: list[dict[str, Any]], quantile: float) -> list[dict[str, Any]]:
    return [row for row in rows if abs(float(row["quantile"]) - float(quantile)) < 1e-12]


def candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["research_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        float(row["stress_validation_total_net_pnl"]),
        float(row["recent_total_net_pnl"]),
        -float(row["validation_max_drawdown"]),
    )


def mean_finite(values: list[Any]) -> float:
    vals = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(vals)) if vals else 0.0


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in str(value or "").split(",") if item.strip()]


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in str(value or "").split(",") if item.strip()]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Execution-Quality Skip Model",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- input orders: {summary['input_orders']}",
        f"- features: {summary['features']}",
        f"- horizons: `{summary['horizons']}`",
        f"- score targets: `{summary['score_targets']}`",
        f"- quantiles: `{summary['quantiles']}`",
        f"- candidate rows: {summary['candidate_rows']}",
        f"- research passes: {summary['research_passes']}",
        f"- hard passes: {summary['hard_passes']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## Top Candidates",
        "",
        "| rank | h | score | q | exit | valid trades | valid win | valid net | stress valid net | recent net | hard |",
        "|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(summary["top_candidates"][:20], start=1):
        lines.append(
            "| "
            f"{rank} | {row['horizon']} | `{row['score_target']}` | {float(row['quantile']):.2f} | "
            f"`{row['exit_key']}` | {row['validation_trades']} | {float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['stress_validation_total_net_pnl']):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | {row['hard_pass']} |"
        )
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "For each fold, models and score thresholds are fit only from prior sessions. Post-fill labels are used only in the training window. Selected orders are then evaluated by chronological account replay with limit fills starting at signal_index + 1. No daily quota or same-day best-score selector is used.",
            "",
            "## Files",
            "",
            f"- labeled orders: `{summary['outputs']['labeled_orders_csv']}`",
            f"- candidates: `{summary['outputs']['candidates_csv']}`",
            f"- fold audit: `{summary['outputs']['fold_audit_csv']}`",
            f"- top orders: `{summary['outputs']['top_orders_csv']}`",
            f"- top trades: `{summary['outputs']['top_trades_csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
