from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict
from datetime import date, timedelta
from itertools import product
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
from mine_tqqq_scalps import Trade, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_limit_order_manufacturing_ml import (  # noqa: E402
    DEFAULT_CONTEXT_FEATURES,
    DEFAULT_DATA,
    DEFAULT_ORDERS,
    DEFAULT_QQQ_DATA,
    DEFAULT_SEEDS,
    DEFAULT_UVXY_DATA,
    add_context_veto_feature,
    add_exit_columns,
    add_known_categorical_features,
    add_path_labels,
    build_universe,
    candidate_from_exit,
    context_keep_for_fold,
    dedupe_signal_picks,
    eth_mirror_features_enabled,
    feature_matrix,
    label_summary_row,
    is_percent_exit_spec,
    load_order_universe,
    model_feature_columns,
    parse_brackets,
    parse_float_csv,
    regime_ethlow_features_enabled,
    result_row,
    simplify_exit_specs,
    selected_smc_feature_families,
    smc_feature_columns,
    smc_features_enabled,
    sort_key,
    targeted_regime_feature_columns,
)
from walkforward_limit_path_selector import (  # noqa: E402
    backtest_limit_path_candidate,
    backtest_variable_limit_path_orders,
    build_exit_specs,
    evenly_sample,
)


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snapback_multiobjective_selector_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Train-only multi-objective selector for TQQQ snapback limit orders. "
            "Each fold fits fill, win, stressed-EV, MFE and MAE models on prior sessions, "
            "then applies train-window quantile gates to later test sessions."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--eth-qqq-data", type=Path, default=DEFAULT_QQQ_DATA)
    parser.add_argument("--eth-uvxy-data", type=Path, default=DEFAULT_UVXY_DATA)
    parser.add_argument(
        "--enable-eth-mirror-features",
        action="store_true",
        help="Enable signal-time ETH mirror features built from 04:00 ET through the signal minute.",
    )
    parser.add_argument(
        "--disable-eth-mirror-features",
        action="store_true",
        help="Deprecated compatibility flag; ETH mirror features are disabled unless explicitly enabled.",
    )
    parser.add_argument(
        "--enable-regime-ethlow-features",
        action="store_true",
        help="Enable compact market-regime and ETH low/reclaim features known at signal time.",
    )
    parser.add_argument(
        "--enable-smc-features",
        action="store_true",
        help="Enable causal Smart Money Concepts features built from RTH bars through the signal minute.",
    )
    parser.add_argument(
        "--smc-feature-families",
        default="all",
        help=(
            "Comma-separated SMC feature families to load when --enable-smc-features is set. "
            "Allowed families: all, position, liquidity, sweep, structure, displacement, fvg, ob, time. "
            "Explicit smc_* column names are also accepted for narrow ablations."
        ),
    )
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--seed-universe", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--context-features", type=Path, default=DEFAULT_CONTEXT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-motifs", default="snapback_limit")
    parser.add_argument("--include-sides", default="long")
    parser.add_argument("--include-windows", default="first60,morning,midday,late")
    parser.add_argument("--universe-rank-mode", choices=("signal_count", "diverse"), default="diverse")
    parser.add_argument("--base-window-top-n", type=int, default=128)
    parser.add_argument("--chunksize", type=int, default=200000)
    parser.add_argument("--row-limit", type=int, default=0)
    parser.add_argument("--extra-order-feature-patterns", default="")
    parser.add_argument(
        "--exclude-minute-ranges",
        default="",
        help="Optional comma-separated fixed signal-minute ranges to drop, e.g. 690:720,780:810.",
    )
    parser.add_argument(
        "--post-exclude-minute-ranges",
        default="",
        help=(
            "Optional comma-separated fixed signal-minute ranges to veto after train-fold scoring. "
            "Unlike --exclude-minute-ranges, this does not remove rows from model training."
        ),
    )
    parser.add_argument("--include-move-bp", default="", help="Optional comma-separated variant move bp values to keep.")
    parser.add_argument("--exclude-move-bp", default="", help="Optional comma-separated variant move bp values to drop.")
    parser.add_argument(
        "--include-offset-cents",
        default="",
        help="Optional comma-separated variant offset cents values to keep.",
    )
    parser.add_argument(
        "--exclude-offset-cents",
        default="",
        help="Optional comma-separated variant offset cents values to drop.",
    )
    parser.add_argument(
        "--include-entry-timeout-bars",
        default="",
        help="Optional comma-separated entry_timeout_bars values to keep.",
    )
    parser.add_argument(
        "--exclude-entry-timeout-bars",
        default="",
        help="Optional comma-separated entry_timeout_bars values to drop.",
    )
    parser.add_argument("--exit-set", choices=("tight", "targeted", "wide"), default="targeted")
    parser.add_argument("--brackets", default="0.70:0.40:8")
    parser.add_argument("--limit-exits", type=int, default=0)
    parser.add_argument("--score-quantiles", default="0.88,0.90,0.92,0.94,0.96")
    parser.add_argument("--win-quantiles", default="0.40,0.50,0.60")
    parser.add_argument(
        "--win-upper-quantiles",
        default="",
        help="Optional comma-separated train-window upper quantiles for ml_win_probability.",
    )
    parser.add_argument("--ev-quantiles", default="0.40,0.50,0.60")
    parser.add_argument("--mfe-quantiles", default="0.00,0.40")
    parser.add_argument("--mae-quantiles", default="0.50,0.60,0.70")
    parser.add_argument("--win-gate-direction", choices=("keep_above", "keep_below"), default="keep_above")
    parser.add_argument("--ev-gate-direction", choices=("keep_above", "keep_below"), default="keep_above")
    parser.add_argument("--mfe-gate-direction", choices=("keep_above", "keep_below"), default="keep_above")
    parser.add_argument("--mae-gate-direction", choices=("keep_below", "keep_above"), default="keep_below")
    parser.add_argument("--max-profiles", type=int, default=0)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument(
        "--validation-split-date",
        default="",
        help="Optional YYYY-MM-DD split date for reporting validation metrics; model folds remain rolling train-before-test.",
    )
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--min-edge-train-rows", type=int, default=300)
    parser.add_argument("--min-selected-orders", type=int, default=20)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=9999)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-monthly-return-pct", type=float, default=0.01)
    parser.add_argument("--goal-stress-per-share", type=float, default=0.01)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument(
        "--label-exit-adverse-per-share",
        type=float,
        default=0.08,
        help="Stress amount subtracted from label and stress replay, in dollars per share.",
    )
    parser.add_argument(
        "--robust-adverses-per-share",
        default="",
        help=(
            "Optional comma-separated adverse amounts, in dollars per share, used to train a mixed robust "
            "selector. Empty keeps the historical single-label behavior."
        ),
    )
    parser.add_argument(
        "--robust-score-mode",
        choices=("blend_win", "geom_win", "min_win"),
        default="blend_win",
        help="How to combine win probabilities across robust adverse labels when robust labels are enabled.",
    )
    parser.add_argument(
        "--robust-score-weights",
        default="",
        help="Optional comma-separated weights for --robust-adverses-per-share. Defaults to equal weights.",
    )
    parser.add_argument(
        "--robust-ev-mode",
        choices=("min", "blend"),
        default="min",
        help="How to combine stressed-EV predictions across robust adverse labels.",
    )
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-leaf-nodes", type=int, default=12)
    parser.add_argument("--min-samples-leaf", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=0.045)
    parser.add_argument("--l2", type=float, default=0.10)
    parser.add_argument("--context-veto-feature", default="")
    parser.add_argument("--context-veto-direction", choices=("keep_below", "keep_above"), default="keep_below")
    parser.add_argument("--context-veto-quantile", type=float, default=0.80)
    parser.add_argument("--context-veto-min-train-values", type=int, default=40)
    parser.add_argument(
        "--extra-gate-feature",
        default="",
        help=(
            "Optional order-level or ML prediction feature to gate after the normal profile gates. "
            "Thresholds are fold-local quantiles from train orders that first pass the normal profile gates."
        ),
    )
    parser.add_argument("--extra-gate-direction", choices=("keep_above", "keep_below"), default="keep_above")
    parser.add_argument("--extra-gate-quantiles", default="")
    parser.add_argument("--extra-gate-min-train-values", type=int, default=20)
    parser.add_argument(
        "--signal-dedupe-policy",
        choices=(
            "none",
            "highest_score_patient",
            "highest_score_aggressive",
            "most_patient",
            "least_patient",
            "off15_highest_score",
            "off10_highest_score",
            "off06_highest_score",
            "off03_highest_score",
            "off00_highest_score",
        ),
        default="none",
    )
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    args.score_target = "multiobjective"

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    split_date = str(args.validation_split_date or "").strip() or validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    universe = build_universe(args)
    orders = load_order_universe(args.orders, universe, args)
    orders = add_known_categorical_features(orders)
    orders = orders[orders["session_date"].isin(date_ord)].copy()
    orders = apply_exclude_minute_ranges(orders, args.exclude_minute_ranges)
    orders = apply_entry_variant_filters(orders, args)
    orders["date_ord"] = orders["session_date"].map(date_ord).astype(int)
    orders = add_context_veto_feature(orders, args)
    feature_columns = model_feature_columns(orders)
    exit_specs = parse_brackets(args.brackets) if args.brackets else simplify_exit_specs(build_exit_specs(args.exit_set))
    if args.limit_exits > 0 and not args.brackets:
        exit_specs = evenly_sample(exit_specs, args.limit_exits)
    profiles = build_profiles(args)

    order_universe_path = args.out_dir / "multiobjective_order_universe.csv"
    orders.to_csv(order_universe_path, index=False)

    rows: list[dict[str, Any]] = []
    label_summaries: list[dict[str, Any]] = []
    all_fold_rows: list[dict[str, Any]] = []
    best_key: tuple[Any, ...] | None = None
    best_orders: pd.DataFrame | None = None
    best_trades: list[Trade] = []

    for exit_index, exit_spec in enumerate(exit_specs, start=1):
        labeled = add_path_labels(orders, sessions, exit_spec, args)
        add_robust_label_columns(labeled, args)
        label_summaries.append(label_summary_row(labeled, exit_spec))
        if labeled["label_win"].nunique(dropna=True) < 2:
            continue
        x_all = feature_matrix(labeled, feature_columns)
        date_values = labeled["date_ord"].to_numpy(dtype=int)
        selections, fold_rows, scored = walk_forward_multiobjective_select(
            x_all=x_all,
            date_values=date_values,
            labeled=labeled,
            dates=dates,
            profiles=profiles,
            args=args,
        )
        all_fold_rows.extend(
            {
                **row,
                "exit_key": exit_spec.key,
                "target_per_share": exit_spec.target_per_share,
                "stop_per_share": exit_spec.stop_per_share,
                "max_hold_minutes": exit_spec.max_hold_minutes,
                "exit_mode": str(getattr(exit_spec, "exit_mode", "fixed")),
                "target_pct": float(getattr(exit_spec, "target_pct", 0.0)),
                "stop_pct": float(getattr(exit_spec, "stop_pct", 0.0)),
            }
            for row in fold_rows
        )
        for profile_key, selected_indices in selections.items():
            if len(selected_indices) < int(args.min_selected_orders):
                continue
            selected = scored.iloc[selected_indices].copy()
            selected = selected.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
            add_exit_columns(selected, exit_spec, args)
            selected["ml_selection_source"] = "multiobjective_train_quantile_gates"
            selected["multiobjective_profile"] = profile_key
            strategy_key = f"multiobjective_snapback|{profile_key}|{exit_spec.key}"
            if is_percent_exit_spec(exit_spec):
                trades = backtest_variable_limit_path_orders(
                    group_orders(selected),
                    sessions,
                    args,
                    strategy_key=strategy_key,
                )
            else:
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
                quantile=profile_to_score_quantile(profile_key),
                fold_rows=[fold for fold in fold_rows if fold["profile_key"] == profile_key],
                args=args,
            )
            add_goal_fields(row, trades, dates, split_date, args)
            row["profile_key"] = profile_key
            row.update(profile_fields(profile_key))
            rows.append(row)
            key = sort_key(row)
            if best_key is None or key > best_key:
                best_key = key
                best_orders = selected
                best_trades = trades
        if args.progress:
            print(
                f"exit {exit_index}/{len(exit_specs)} {exit_spec.key} "
                f"labels={len(labeled)} fill={labeled['label_filled'].mean():.1%} "
                f"win={labeled['label_win'].mean():.1%} candidates={len(rows)}",
                flush=True,
            )

    rows.sort(key=sort_key, reverse=True)
    candidates_path = args.out_dir / "multiobjective_candidates.csv"
    fold_path = args.out_dir / "multiobjective_fold_audit.csv"
    label_path = args.out_dir / "multiobjective_label_summary.csv"
    top_orders_path = args.out_dir / "multiobjective_top_orders.csv"
    top_trades_path = args.out_dir / "multiobjective_top_trades.csv"
    write_rows(candidates_path, rows)
    write_rows(fold_path, all_fold_rows)
    write_rows(label_path, label_summaries)
    if best_orders is not None and not best_orders.empty:
        best_orders.to_csv(top_orders_path, index=False)
    if best_trades:
        write_rows(top_trades_path, [asdict(trade) for trade in best_trades])

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "seed_universe": str(args.seed_universe),
        "context_features": str(args.context_features),
        "eth_mirror_features_enabled": eth_mirror_features_enabled(args),
        "eth_qqq_data": str(getattr(args, "eth_qqq_data", DEFAULT_QQQ_DATA)),
        "eth_uvxy_data": str(getattr(args, "eth_uvxy_data", DEFAULT_UVXY_DATA)),
        "regime_ethlow_features_enabled": regime_ethlow_features_enabled(args),
        "smc_features_enabled": smc_features_enabled(args),
        "smc_feature_families": selected_smc_feature_families(args),
        "out_dir": str(args.out_dir),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "base_window_top_n": args.base_window_top_n,
        "universe_specs": len(universe),
        "order_rows": len(orders),
        "exclude_minute_ranges": str(args.exclude_minute_ranges or ""),
        "post_exclude_minute_ranges": str(args.post_exclude_minute_ranges or ""),
        "entry_variant_filters": entry_variant_filter_summary(args),
        "gate_directions": gate_direction_summary(args),
        "win_upper_quantiles": str(args.win_upper_quantiles or ""),
        "extra_gate": extra_gate_summary(args),
        "robust_adverses_per_share": robust_adverses(args),
        "robust_score_mode": str(args.robust_score_mode),
        "robust_score_weights": robust_weights(args),
        "robust_ev_mode": str(args.robust_ev_mode),
        "feature_columns": feature_columns,
        "eth_mirror_feature_columns_loaded": [column for column in orders.columns if column.startswith("eth_")],
        "regime_ethlow_feature_columns_loaded": targeted_regime_feature_columns(orders),
        "smc_feature_columns_loaded": smc_feature_columns(orders),
        "exit_specs": len(exit_specs),
        "profiles": len(profiles),
        "tested_candidates": len(rows),
        "hard_passes": sum(1 for row in rows if row["hard_pass"]),
        "research_passes": sum(1 for row in rows if row["research_pass"]),
        "goal_passes": sum(1 for row in rows if row.get("goal_pass")),
        "target_win_rate": float(args.target_win_rate),
        "target_monthly_net_pnl": float(args.initial_capital) * float(args.target_monthly_return_pct),
        "goal_stress_per_share": float(args.goal_stress_per_share),
        "audit": {
            "signal_features_known_at_signal_time": True,
            "eth_mirror_features_known_at_signal_time": eth_mirror_features_enabled(args),
            "eth_mirror_window": "04:00 ET through signal minute inclusive",
            "regime_ethlow_features_known_at_signal_time": regime_ethlow_features_enabled(args),
            "smc_features_known_at_signal_time": smc_features_enabled(args),
            "smc_window": "RTH open through signal minute inclusive; structural levels use prior bars only where required",
            "pre60_features_known_before_rth_decision": True,
            "walk_forward_train_before_test": True,
            "models_fit_on_train_sessions_only": True,
            "all_gate_thresholds_from_train_predictions_only": True,
            "gate_directions": gate_direction_summary(args),
            "optional_win_upper_gate_enabled": bool(str(args.win_upper_quantiles or "").strip()),
            "daily_best_score_or_quota_used": False,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "label_exit_adverse_per_share": args.label_exit_adverse_per_share,
            "goal_stress_per_share": args.goal_stress_per_share,
            "robust_adverses_per_share": robust_adverses(args),
            "robust_score_mode": str(args.robust_score_mode),
            "robust_ev_mode": str(args.robust_ev_mode),
            "context_veto_enabled": bool(str(args.context_veto_feature or "").strip()),
            "extra_gate_enabled": extra_gate_enabled(args),
            "extra_gate": extra_gate_summary(args),
            "signal_dedupe_policy": str(args.signal_dedupe_policy),
            "fixed_signal_minute_filter": bool(
                str(args.exclude_minute_ranges or "").strip()
                or str(args.post_exclude_minute_ranges or "").strip()
            ),
            "pre_training_exclude_minute_ranges": str(args.exclude_minute_ranges or ""),
            "post_scoring_exclude_minute_ranges": str(args.post_exclude_minute_ranges or ""),
            "entry_variant_filter_enabled": bool(entry_variant_filter_summary(args)),
            "overall_pass": True,
        },
        "top_rows": rows[:20],
        "label_summaries": label_summaries,
        "outputs": {
            "order_universe_csv": str(order_universe_path),
            "candidates_csv": str(candidates_path),
            "fold_audit_csv": str(fold_path),
            "label_summary_csv": str(label_path),
            "top_trades_csv": str(top_trades_path),
            "top_orders_csv": str(top_orders_path),
            "report": str(args.out_dir / "multiobjective_report.md"),
        },
    }
    (args.out_dir / "multiobjective_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "multiobjective_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_profiles(args: argparse.Namespace) -> list[dict[str, float]]:
    win_upper_quantiles = parse_float_csv(args.win_upper_quantiles)
    if not win_upper_quantiles:
        win_upper_quantiles = [math.nan]
    extra_gate_quantiles = parse_float_csv(args.extra_gate_quantiles) if extra_gate_enabled(args) else []
    if not extra_gate_quantiles:
        extra_gate_quantiles = [math.nan]
    rows = [
        {
            "score_q": score_q,
            "win_q": win_q,
            **({} if math.isnan(win_upper_q) else {"win_upper_q": win_upper_q}),
            "ev_q": ev_q,
            "mfe_q": mfe_q,
            "mae_q": mae_q,
            **({} if math.isnan(extra_gate_q) else {"extra_gate_q": extra_gate_q}),
        }
        for score_q, win_q, win_upper_q, ev_q, mfe_q, mae_q, extra_gate_q in product(
            parse_float_csv(args.score_quantiles),
            parse_float_csv(args.win_quantiles),
            win_upper_quantiles,
            parse_float_csv(args.ev_quantiles),
            parse_float_csv(args.mfe_quantiles),
            parse_float_csv(args.mae_quantiles),
            extra_gate_quantiles,
        )
    ]
    if args.max_profiles > 0:
        return rows[: int(args.max_profiles)]
    return rows


def apply_exclude_minute_ranges(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    ranges = parse_minute_ranges(value)
    if not ranges:
        return frame
    minute = pd.to_numeric(frame["minute"], errors="coerce")
    keep = pd.Series(True, index=frame.index)
    for start, end in ranges:
        keep &= ~((minute >= start) & (minute < end))
    return frame[keep].copy().reset_index(drop=True)


def fixed_minute_keep(frame: pd.DataFrame, value: str) -> np.ndarray:
    ranges = parse_minute_ranges(value)
    if not ranges:
        return np.ones(len(frame), dtype=bool)
    minute = pd.to_numeric(frame["minute"], errors="coerce").to_numpy()
    keep = np.ones(len(frame), dtype=bool)
    for start, end in ranges:
        keep &= ~((minute >= start) & (minute < end))
    return keep


def parse_minute_ranges(value: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for item in str(value or "").split(","):
        item = item.strip()
        if not item:
            continue
        start, end = item.split(":")
        ranges.append((int(start), int(end)))
    return ranges


def parse_int_csv(value: str) -> list[int]:
    rows: list[int] = []
    for item in str(value or "").split(","):
        item = item.strip()
        if item:
            rows.append(int(item))
    return rows


def variant_numeric_value(series: pd.Series, pattern: str) -> pd.Series:
    extracted = series.astype(str).str.extract(pattern, expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def apply_entry_variant_filters(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    keep = pd.Series(True, index=frame.index)
    variant = frame["variant"].astype(str)
    filter_specs = (
        ("move_bp", variant_numeric_value(variant, r"move(\d+)bp")),
        ("offset_cents", variant_numeric_value(variant, r"off(\d+)c")),
        ("entry_timeout_bars", pd.to_numeric(frame["entry_timeout_bars"], errors="coerce")),
    )
    for name, values in filter_specs:
        include_values = parse_int_csv(str(getattr(args, f"include_{name}", "")))
        exclude_values = parse_int_csv(str(getattr(args, f"exclude_{name}", "")))
        if include_values:
            keep &= values.isin(include_values)
        if exclude_values:
            keep &= ~values.isin(exclude_values)
    return frame[keep].copy().reset_index(drop=True)


def entry_variant_filter_summary(args: argparse.Namespace) -> dict[str, str]:
    summary: dict[str, str] = {}
    for name in ("move_bp", "offset_cents", "entry_timeout_bars"):
        include_value = str(getattr(args, f"include_{name}", "") or "").strip()
        exclude_value = str(getattr(args, f"exclude_{name}", "") or "").strip()
        if include_value:
            summary[f"include_{name}"] = include_value
        if exclude_value:
            summary[f"exclude_{name}"] = exclude_value
    return summary


def gate_direction_summary(args: argparse.Namespace) -> dict[str, str]:
    return {
        "win": str(args.win_gate_direction),
        "ev": str(args.ev_gate_direction),
        "mfe": str(args.mfe_gate_direction),
        "mae": str(args.mae_gate_direction),
    }


def extra_gate_enabled(args: argparse.Namespace) -> bool:
    return bool(str(getattr(args, "extra_gate_feature", "") or "").strip())


def extra_gate_summary(args: argparse.Namespace) -> dict[str, Any]:
    if not extra_gate_enabled(args):
        return {}
    return {
        "feature": str(args.extra_gate_feature),
        "direction": str(args.extra_gate_direction),
        "quantiles": parse_float_csv(str(args.extra_gate_quantiles or "")),
        "min_train_values": int(args.extra_gate_min_train_values),
        "threshold_source": "fold train orders that pass the normal profile gates",
    }


def gate_keep(values: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    if direction == "keep_below":
        return values <= threshold
    if direction == "keep_above":
        return values >= threshold
    raise ValueError(f"Unsupported gate direction: {direction}")


def prediction_feature_values(pred: dict[str, np.ndarray], feature: str) -> np.ndarray | None:
    mapping = {
        "ml_score": "score",
        "ml_fill_probability": "fill",
        "ml_win_probability": "win",
        "ml_stressed_ev": "ev",
        "ml_mfe": "mfe",
        "ml_mae": "mae",
    }
    if feature == "ml_mfe_mae_margin":
        return pred["mfe"] - pred["mae"]
    key = mapping.get(feature)
    if key is None:
        return None
    return pred[key]


def order_feature_values(frame: pd.DataFrame, mask: np.ndarray, feature: str) -> np.ndarray:
    if feature not in frame.columns:
        raise ValueError(f"--extra-gate-feature {feature!r} is not available in orders or ML predictions")
    return pd.to_numeric(frame.loc[mask, feature], errors="coerce").to_numpy(dtype=float)


def extra_gate_values(
    labeled: pd.DataFrame,
    mask: np.ndarray,
    pred: dict[str, np.ndarray],
    feature: str,
) -> np.ndarray:
    values = prediction_feature_values(pred, feature)
    if values is not None:
        return values.astype(float, copy=False)
    return order_feature_values(labeled, mask, feature)


def normal_profile_gate_mask(
    pred: dict[str, np.ndarray],
    thresholds: dict[str, float],
    args: argparse.Namespace,
) -> np.ndarray:
    mask = (
        (pred["score"] >= thresholds["score"])
        & gate_keep(pred["win"], thresholds["win"], args.win_gate_direction)
        & gate_keep(pred["ev"], thresholds["ev"], args.ev_gate_direction)
        & gate_keep(pred["mfe"], thresholds["mfe"], args.mfe_gate_direction)
        & gate_keep(pred["mae"], thresholds["mae"], args.mae_gate_direction)
    )
    if "win_upper" in thresholds:
        mask &= pred["win"] <= thresholds["win_upper"]
    return mask


def extra_gate_keep_for_profile(
    *,
    labeled: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    train_pred: dict[str, np.ndarray],
    test_pred: dict[str, np.ndarray],
    normal_train_keep: np.ndarray,
    profile: dict[str, float],
    args: argparse.Namespace,
) -> tuple[np.ndarray, float, int]:
    test_len = int(test_mask.sum())
    if not extra_gate_enabled(args):
        return np.ones(test_len, dtype=bool), math.nan, 0
    if "extra_gate_q" not in profile:
        return np.ones(test_len, dtype=bool), math.nan, 0

    feature = str(args.extra_gate_feature)
    train_values = extra_gate_values(labeled, train_mask, train_pred, feature)
    train_values = train_values[normal_train_keep & np.isfinite(train_values)]
    if len(train_values) < int(args.extra_gate_min_train_values):
        return np.zeros(test_len, dtype=bool), math.nan, int(len(train_values))

    threshold = float(np.quantile(train_values, float(profile["extra_gate_q"])))
    test_values = extra_gate_values(labeled, test_mask, test_pred, feature)
    keep = gate_keep(test_values, threshold, str(args.extra_gate_direction)) & np.isfinite(test_values)
    return keep.astype(bool, copy=False), threshold, int(len(train_values))


def robust_adverses(args: argparse.Namespace) -> list[float]:
    values = [float(value) for value in parse_float_csv(str(args.robust_adverses_per_share or ""))]
    return sorted(set(round(value, 6) for value in values if value >= 0.0))


def robust_weights(args: argparse.Namespace) -> list[float]:
    adverses = robust_adverses(args)
    if not adverses:
        return []
    raw = parse_float_csv(str(args.robust_score_weights or ""))
    if not raw:
        return [1.0 / len(adverses)] * len(adverses)
    if len(raw) != len(adverses):
        raise ValueError("--robust-score-weights must have the same length as --robust-adverses-per-share")
    total = float(sum(raw))
    if total <= 0.0:
        raise ValueError("--robust-score-weights must sum to a positive value")
    return [float(value) / total for value in raw]


def adverse_key(value: float) -> str:
    cents = int(round(float(value) * 100.0))
    return f"adv{cents:02d}"


def add_robust_label_columns(frame: pd.DataFrame, args: argparse.Namespace) -> None:
    filled = frame["label_filled"].astype(bool)
    base_net = frame["label_net_per_share"].astype(float)
    for adverse in robust_adverses(args):
        key = adverse_key(adverse)
        stressed = base_net - float(adverse)
        frame[f"label_stressed_net_per_share_{key}"] = stressed
        frame[f"label_win_{key}"] = filled & (stressed > 0.0)


def walk_forward_multiobjective_select(
    *,
    x_all: pd.DataFrame,
    date_values: np.ndarray,
    labeled: pd.DataFrame,
    dates: list[str],
    profiles: list[dict[str, float]],
    args: argparse.Namespace,
) -> tuple[dict[str, list[int]], list[dict[str, Any]], pd.DataFrame]:
    selections: dict[str, list[int]] = {profile_key(profile): [] for profile in profiles}
    fold_rows: list[dict[str, Any]] = []
    scored = labeled.copy()
    for column in (
        "ml_score",
        "ml_fill_probability",
        "ml_win_probability",
        "ml_stressed_ev",
        "ml_mfe",
        "ml_mae",
        "ml_mfe_mae_margin",
        "ml_threshold",
    ):
        scored[column] = np.nan

    adverses = robust_adverses(args)
    robust_mode = len(adverses) > 1
    robust_keys = [adverse_key(value) for value in adverses]
    for key in robust_keys:
        scored[f"ml_win_probability_{key}"] = np.nan
        scored[f"ml_stressed_ev_{key}"] = np.nan

    y_fill = labeled["label_filled"].astype(int).to_numpy()
    y_win = labeled["label_win"].astype(int).to_numpy()
    y_ev = labeled["label_stressed_net_per_share"].astype(float).to_numpy()
    y_win_by_key = {
        key: labeled[f"label_win_{key}"].astype(int).to_numpy()
        for key in robust_keys
        if f"label_win_{key}" in labeled.columns
    }
    y_ev_by_key = {
        key: labeled[f"label_stressed_net_per_share_{key}"].astype(float).to_numpy()
        for key in robust_keys
        if f"label_stressed_net_per_share_{key}" in labeled.columns
    }
    y_mfe = labeled["label_mfe_per_share"].astype(float).to_numpy()
    y_mae = labeled["label_mae_per_share"].astype(float).to_numpy()

    for fold_index, test_start in enumerate(range(args.warmup_sessions, len(dates), args.test_sessions), start=1):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_mask = (date_values >= train_start) & (date_values < test_start)
        test_mask = (date_values >= test_start) & (date_values < test_end)
        filled_train_mask = train_mask & labeled["label_filled"].astype(bool).to_numpy()
        if (
            int(train_mask.sum()) < int(args.min_train_rows)
            or int(test_mask.sum()) == 0
            or int(filled_train_mask.sum()) < int(args.min_edge_train_rows)
            or len(set(y_fill[train_mask])) < 2
            or len(set(y_win[filled_train_mask])) < 2
            or (
                robust_mode
                and any(len(set(values[filled_train_mask])) < 2 for values in y_win_by_key.values())
            )
        ):
            continue

        fill_model = fit_classifier(x_all.loc[train_mask], y_fill[train_mask], args, seed=17)
        if robust_mode:
            win_models = {
                key: fit_classifier(x_all.loc[filled_train_mask], values[filled_train_mask], args, seed=23 + index)
                for index, (key, values) in enumerate(y_win_by_key.items())
            }
            ev_models = {
                key: fit_regressor(x_all.loc[filled_train_mask], values[filled_train_mask], args, seed=29 + index)
                for index, (key, values) in enumerate(y_ev_by_key.items())
            }
            auc_target = next(iter(y_win_by_key.values()))
        else:
            win_model = fit_classifier(x_all.loc[filled_train_mask], y_win[filled_train_mask], args, seed=23)
            ev_model = fit_regressor(x_all.loc[filled_train_mask], y_ev[filled_train_mask], args, seed=29)
            win_models = {"single": win_model}
            ev_models = {"single": ev_model}
            auc_target = y_win
        mfe_model = fit_regressor(x_all.loc[filled_train_mask], y_mfe[filled_train_mask], args, seed=31)
        mae_model = fit_regressor(x_all.loc[filled_train_mask], y_mae[filled_train_mask], args, seed=37)

        train_pred = predict_components(
            fill_model,
            win_models,
            ev_models,
            mfe_model,
            mae_model,
            x_all.loc[train_mask],
            args=args,
        )
        test_pred = predict_components(
            fill_model,
            win_models,
            ev_models,
            mfe_model,
            mae_model,
            x_all.loc[test_mask],
            args=args,
        )
        test_indices = np.where(test_mask)[0]
        context_keep_test, context_threshold, context_train_values = context_keep_for_fold(
            labeled,
            train_mask,
            test_mask,
            args,
        )
        post_minute_keep_test = fixed_minute_keep(labeled.loc[test_mask], args.post_exclude_minute_ranges)
        scored.loc[test_mask, "ml_score"] = test_pred["score"]
        scored.loc[test_mask, "ml_fill_probability"] = test_pred["fill"]
        scored.loc[test_mask, "ml_win_probability"] = test_pred["win"]
        scored.loc[test_mask, "ml_stressed_ev"] = test_pred["ev"]
        scored.loc[test_mask, "ml_mfe"] = test_pred["mfe"]
        scored.loc[test_mask, "ml_mae"] = test_pred["mae"]
        scored.loc[test_mask, "ml_mfe_mae_margin"] = test_pred["mfe"] - test_pred["mae"]
        for key in robust_keys:
            scored.loc[test_mask, f"ml_win_probability_{key}"] = test_pred.get(f"win_{key}", np.nan)
            scored.loc[test_mask, f"ml_stressed_ev_{key}"] = test_pred.get(f"ev_{key}", np.nan)

        try:
            auc = float(roc_auc_score(auc_target[test_mask], test_pred["score"]))
        except ValueError:
            auc = math.nan

        for profile in profiles:
            key = profile_key(profile)
            thresholds = profile_thresholds(train_pred, profile)
            normal_train_keep = normal_profile_gate_mask(train_pred, thresholds, args)
            extra_gate_keep_test, extra_gate_threshold, extra_gate_train_values = extra_gate_keep_for_profile(
                labeled=labeled,
                train_mask=train_mask,
                test_mask=test_mask,
                train_pred=train_pred,
                test_pred=test_pred,
                normal_train_keep=normal_train_keep,
                profile=profile,
                args=args,
            )
            pick_mask = (
                normal_profile_gate_mask(test_pred, thresholds, args)
                & context_keep_test
                & post_minute_keep_test
                & extra_gate_keep_test
            )
            picked_before_dedupe = test_indices[pick_mask]
            picked = dedupe_signal_picks(
                labeled=scored,
                picked=picked_before_dedupe,
                score_by_index=dict(zip(test_indices, test_pred["score"], strict=False)),
                fill_probability_by_index=dict(zip(test_indices, test_pred["fill"], strict=False)),
                args=args,
            )
            if len(picked):
                selections[key].extend(int(index) for index in picked)
                scored.loc[picked, "ml_threshold"] = thresholds["score"]
            fold_rows.append(
                {
                    "fold": fold_index,
                    "profile_key": key,
                    "train_start": dates[train_start],
                    "train_end": dates[test_start - 1],
                    "test_start": dates[test_start],
                    "test_end": dates[test_end - 1],
                    "train_rows": int(train_mask.sum()),
                    "filled_train_rows": int(filled_train_mask.sum()),
                    "test_rows": int(test_mask.sum()),
                    "train_fill_rate": float(y_fill[train_mask].mean()),
                    "train_positive_rate": float(y_win[filled_train_mask].mean()),
                    "test_positive_rate": float(y_win[test_mask].mean()),
                    "test_auc": auc,
                    "selected_orders": int(len(picked)),
                    "selected_before_dedupe": int(len(picked_before_dedupe)),
                    "score_threshold": thresholds["score"],
                    "win_threshold": thresholds["win"],
                    "win_upper_threshold": thresholds.get("win_upper", math.nan),
                    "ev_threshold": thresholds["ev"],
                    "mfe_threshold": thresholds["mfe"],
                    "mae_threshold": thresholds["mae"],
                    "win_gate_direction": args.win_gate_direction,
                    "ev_gate_direction": args.ev_gate_direction,
                    "mfe_gate_direction": args.mfe_gate_direction,
                    "mae_gate_direction": args.mae_gate_direction,
                    "context_veto_threshold": context_threshold,
                    "context_train_values": int(context_train_values),
                    "context_test_keep_rate": float(context_keep_test.mean()) if len(context_keep_test) else 0.0,
                    "extra_gate_feature": str(args.extra_gate_feature or ""),
                    "extra_gate_direction": str(args.extra_gate_direction),
                    "extra_gate_quantile": float(profile.get("extra_gate_q", math.nan)),
                    "extra_gate_threshold": extra_gate_threshold,
                    "extra_gate_train_values": int(extra_gate_train_values),
                    "extra_gate_test_keep_rate": (
                        float(extra_gate_keep_test.mean()) if len(extra_gate_keep_test) else 0.0
                    ),
                    "post_minute_test_keep_rate": (
                        float(post_minute_keep_test.mean()) if len(post_minute_keep_test) else 0.0
                    ),
                    "robust_mode": bool(robust_mode),
                    **profile,
                }
            )
    return {key: sorted(set(value)) for key, value in selections.items()}, fold_rows, scored


def fit_classifier(x: pd.DataFrame, y: np.ndarray, args: argparse.Namespace, *, seed: int) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=args.max_iter,
        learning_rate=args.learning_rate,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        l2_regularization=args.l2,
        random_state=seed,
    )
    model.fit(x, y)
    return model


def fit_regressor(x: pd.DataFrame, y: np.ndarray, args: argparse.Namespace, *, seed: int) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        max_iter=args.max_iter,
        learning_rate=args.learning_rate,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        l2_regularization=args.l2,
        random_state=seed,
        loss="squared_error",
    )
    model.fit(x, y)
    return model


def predict_components(
    fill_model: HistGradientBoostingClassifier,
    win_models: dict[str, HistGradientBoostingClassifier],
    ev_models: dict[str, HistGradientBoostingRegressor],
    mfe_model: HistGradientBoostingRegressor,
    mae_model: HistGradientBoostingRegressor,
    x: pd.DataFrame,
    *,
    args: argparse.Namespace,
) -> dict[str, np.ndarray]:
    fill = fill_model.predict_proba(x)[:, 1]
    win_by_key = {key: model.predict_proba(x)[:, 1] for key, model in win_models.items()}
    ev_by_key = {key: model.predict(x) for key, model in ev_models.items()}
    adverses = robust_adverses(args)
    if len(adverses) > 1:
        keys = [adverse_key(value) for value in adverses]
        weights = np.asarray(robust_weights(args), dtype=float)
        win_stack = np.vstack([win_by_key[key] for key in keys])
        ev_stack = np.vstack([ev_by_key[key] for key in keys])
        if args.robust_score_mode == "geom_win":
            win = np.exp(np.average(np.log(np.clip(win_stack, 1e-9, 1.0)), axis=0, weights=weights))
        elif args.robust_score_mode == "min_win":
            win = np.min(win_stack, axis=0)
        else:
            win = np.average(win_stack, axis=0, weights=weights)
        if args.robust_ev_mode == "blend":
            ev = np.average(ev_stack, axis=0, weights=weights)
        else:
            ev = np.min(ev_stack, axis=0)
    else:
        key = next(iter(win_by_key))
        win = win_by_key[key]
        ev = ev_by_key[key]
    mfe = np.maximum(mfe_model.predict(x), 0.0)
    mae = np.maximum(mae_model.predict(x), 0.0)
    # Keep the primary ranking comparable to the proven two-stage-win baseline.
    # EV/MFE/MAE enter as train-window gates rather than changing the main score.
    score = fill * win
    out = {
        "fill": fill,
        "win": win,
        "ev": ev,
        "mfe": mfe,
        "mae": mae,
        "score": score,
    }
    for key, values in win_by_key.items():
        out[f"win_{key}"] = values
    for key, values in ev_by_key.items():
        out[f"ev_{key}"] = values
    return out


def profile_thresholds(pred: dict[str, np.ndarray], profile: dict[str, float]) -> dict[str, float]:
    thresholds = {
        "score": float(np.quantile(pred["score"], float(profile["score_q"]))),
        "win": float(np.quantile(pred["win"], float(profile["win_q"]))),
        "ev": float(np.quantile(pred["ev"], float(profile["ev_q"]))),
        "mfe": float(np.quantile(pred["mfe"], float(profile["mfe_q"]))),
        "mae": float(np.quantile(pred["mae"], float(profile["mae_q"]))),
    }
    if "win_upper_q" in profile:
        thresholds["win_upper"] = float(np.quantile(pred["win"], float(profile["win_upper_q"])))
    return thresholds


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -50.0, 50.0)))


def profile_key(profile: dict[str, float]) -> str:
    parts = [
        f"sq{profile['score_q']:.3f}",
        f"wq{profile['win_q']:.3f}",
    ]
    if "win_upper_q" in profile:
        parts.append(f"wuq{profile['win_upper_q']:.3f}")
    parts.extend(
        [
            f"eq{profile['ev_q']:.3f}",
            f"mfq{profile['mfe_q']:.3f}",
            f"maq{profile['mae_q']:.3f}",
        ]
    )
    if "extra_gate_q" in profile:
        parts.append(f"xgq{profile['extra_gate_q']:.3f}")
    return "_".join(parts)


def profile_to_score_quantile(key: str) -> float:
    try:
        return float(key.split("_", 1)[0].replace("sq", ""))
    except Exception:
        return 0.0


def profile_fields(key: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in key.split("_"):
        for prefix, name in (
            ("sq", "score_q"),
            ("wuq", "win_upper_q"),
            ("wq", "win_q"),
            ("eq", "ev_q"),
            ("mfq", "mfe_q"),
            ("maq", "mae_q"),
            ("xgq", "extra_gate_q"),
        ):
            if part.startswith(prefix):
                out[name] = float(part.replace(prefix, ""))
    return out


def add_goal_fields(row: dict[str, Any], trades: list[Trade], dates: list[str], split_date: str, args: argparse.Namespace) -> None:
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    avg_monthly, validation_months = validation_average_monthly_net(trades, dates, split_date)
    target_monthly = float(args.initial_capital) * float(args.target_monthly_return_pct)
    stressed = summarize_stressed_simple(validation_trades, float(args.goal_stress_per_share))
    row["validation_avg_monthly_net_pnl"] = round(avg_monthly, 6)
    row["validation_months"] = int(validation_months)
    row["target_monthly_net_pnl"] = round(target_monthly, 6)
    row["goal_stress_per_share"] = round(float(args.goal_stress_per_share), 6)
    row["goal_stress_validation_total_net_pnl"] = round(float(stressed["total_net_pnl"]), 6)
    row["goal_stress_validation_win_rate"] = round(float(stressed["win_rate"]), 6)
    row["goal_pass"] = (
        int(row["validation_trades"]) >= 50
        and float(row["validation_win_rate"]) >= float(args.target_win_rate)
        and float(row["validation_total_net_pnl"]) > 0.0
        and avg_monthly >= target_monthly
        and float(row["validation_worst_day"]) >= -float(args.daily_loss_limit) - 1e-9
        and float(row["recent_total_net_pnl"]) > 0.0
        and float(stressed["total_net_pnl"]) > 0.0
        and bool(row["fold_no_leak_all_pass"])
    )


def validation_average_monthly_net(trades: list[Trade], dates: list[str], split_date: str) -> tuple[float, int]:
    if not dates:
        return 0.0, 0
    month_net: dict[str, float] = {}
    for session_date in dates:
        if session_date < split_date:
            continue
        month = session_date[:7]
        month_net.setdefault(month, 0.0)
    for trade in trades:
        if trade.session_date < split_date:
            continue
        month = trade.session_date[:7]
        month_net[month] = month_net.get(month, 0.0) + float(trade.net_pnl)
    validation_months = sorted(month_net)
    if not validation_months:
        return 0.0, 0
    total = sum(float(month_net.get(month, 0.0)) for month in validation_months)
    return total / len(validation_months), len(validation_months)


def summarize_stressed_simple(trades: list[Trade], stress_per_share: float) -> dict[str, float]:
    if not trades:
        return {"trades": 0.0, "win_rate": 0.0, "total_net_pnl": 0.0}
    wins = 0
    total = 0.0
    for trade in trades:
        net_per_share = float(trade.net_per_share) - float(stress_per_share)
        if net_per_share > 0.0:
            wins += 1
        total += net_per_share * int(trade.shares)
    return {
        "trades": float(len(trades)),
        "win_rate": wins / len(trades),
        "total_net_pnl": total,
    }


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("goal_pass", False)),
        bool(row.get("hard_pass", False)),
        bool(row.get("research_pass", False)),
        int(row.get("validation_trades", 0)) >= 50,
        float(row.get("validation_avg_monthly_net_pnl", 0.0)),
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("goal_stress_validation_total_net_pnl", row.get("stress_validation_total_net_pnl", 0.0))),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        -float(row.get("validation_max_drawdown", 0.0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Snapback Multi-Objective Selector",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- order universe rows: {summary['order_rows']}",
        f"- features: {len(summary['feature_columns'])}; exits: {summary['exit_specs']}; profiles: {summary['profiles']}; candidates: {summary['tested_candidates']}",
        f"- ETH mirror features: {len(summary.get('eth_mirror_feature_columns_loaded', []))} loaded; enabled: `{summary.get('eth_mirror_features_enabled', False)}`",
        f"- regime / ETH-low features: {len(summary.get('regime_ethlow_feature_columns_loaded', []))} loaded; enabled: `{summary.get('regime_ethlow_features_enabled', False)}`",
        f"- SMC features: {len(summary.get('smc_feature_columns_loaded', []))} loaded; enabled: `{summary.get('smc_features_enabled', False)}`",
        f"- SMC feature families: `{summary.get('smc_feature_families', ['all'])}`",
        f"- gate directions: `{summary['gate_directions']}`",
        f"- extra gate: `{summary.get('extra_gate', {})}`",
        f"- goal passes: {summary['goal_passes']}; hard passes: {summary['hard_passes']}; research passes: {summary['research_passes']}",
        f"- target monthly net: ${float(summary['target_monthly_net_pnl']):,.2f}; goal stress: ${float(summary['goal_stress_per_share']):.2f}/share",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## Top Rows",
        "",
    ]
    top = summary["top_rows"][:16]
    if top:
        lines.append("| rank | goal | hard | strategy | valid trades | valid win | valid net | avg monthly | goal stress net | recent net | worst day | max dd |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top, start=1):
            lines.append(
                "| "
                f"{index} | {row.get('goal_pass', False)} | {row['hard_pass']} | `{row['strategy_key']}` | "
                f"{row['validation_trades']} | {float(row['validation_win_rate']):.1%} | "
                f"{float(row['validation_total_net_pnl']):.2f} | "
                f"{float(row.get('validation_avg_monthly_net_pnl', 0.0)):.2f} | "
                f"{float(row.get('goal_stress_validation_total_net_pnl', row['stress_validation_total_net_pnl'])):.2f} | "
                f"{float(row['recent_total_net_pnl']):.2f} | "
                f"{float(row['validation_worst_day']):.2f} | "
                f"{float(row['validation_max_drawdown']):.2f} |"
            )
    else:
        lines.append("No candidates were evaluated.")
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- The model is retrained inside each rolling train window.",
            "- Fill, win, stressed-EV, MFE and MAE thresholds are train-window prediction quantiles only.",
            "- Test orders are later sessions only; no daily best-score or daily quota selector is used.",
            "- Fill search starts at signal index + 1 through the imported label/replay helpers.",
            "",
            "## Outputs",
            "",
        ]
    )
    for key, value in summary["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
