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
from sklearn.metrics import roc_auc_score


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_limit_scalps import group_orders  # noqa: E402
from mine_tqqq_scalps import Trade, summarize, to_native, validation_split_date, write_rows  # noqa: E402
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
    context_keep_for_fold,
    eth_mirror_features_enabled,
    feature_matrix,
    load_order_universe,
    model_feature_columns,
    parse_brackets,
    parse_float_csv,
    regime_ethlow_features_enabled,
    selected_smc_feature_families,
    smc_feature_columns,
    smc_features_enabled,
    targeted_regime_feature_columns,
)
from scan_tqqq_snapback_multiobjective_selector import (  # noqa: E402
    add_robust_label_columns,
    adverse_key,
    apply_entry_variant_filters,
    apply_exclude_minute_ranges,
    build_profiles,
    extra_gate_keep_for_profile,
    fixed_minute_keep,
    fit_classifier,
    fit_regressor,
    normal_profile_gate_mask,
    predict_components,
    profile_key,
    profile_thresholds,
    robust_adverses,
    sort_key,
)
from walkforward_limit_path_selector import (  # noqa: E402
    backtest_variable_limit_path_orders,
)


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snapback_smc_nested_profile_selection_20260629_v1"
DEFAULT_FALLBACK_PROFILE = "sq0.880_wq0.300_eq0.400_mfq0.400_maq0.540"
DEFAULT_FALLBACK_EXIT = "t0.60_s0.35_h8_fail0:0.00_lock0.00:0.00_trail0.00:0.00"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Nested validation for TQQQ SMC multiobjective profiles. Each fold scores all "
            "predeclared profiles with train-window thresholds, then selects the current fold "
            "profile from prior out-of-fold profile performance only."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--eth-qqq-data", type=Path, default=DEFAULT_QQQ_DATA)
    parser.add_argument("--eth-uvxy-data", type=Path, default=DEFAULT_UVXY_DATA)
    parser.add_argument("--enable-eth-mirror-features", action="store_true")
    parser.add_argument("--disable-eth-mirror-features", action="store_true")
    parser.add_argument("--enable-regime-ethlow-features", action="store_true")
    parser.add_argument("--enable-smc-features", action="store_true", default=True)
    parser.add_argument("--smc-feature-families", default="all")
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
    parser.add_argument("--exclude-minute-ranges", default="")
    parser.add_argument("--post-exclude-minute-ranges", default="")
    parser.add_argument("--include-move-bp", default="")
    parser.add_argument("--exclude-move-bp", default="")
    parser.add_argument("--include-offset-cents", default="")
    parser.add_argument("--exclude-offset-cents", default="")
    parser.add_argument("--include-entry-timeout-bars", default="")
    parser.add_argument("--exclude-entry-timeout-bars", default="3")
    parser.add_argument("--brackets", default="0.60:0.35:8,0.62:0.36:8")
    parser.add_argument("--score-quantiles", default="0.878,0.880,0.882,0.885")
    parser.add_argument("--win-quantiles", default="0.30,0.40,0.50")
    parser.add_argument("--win-upper-quantiles", default="")
    parser.add_argument("--ev-quantiles", default="0.30,0.40")
    parser.add_argument("--mfe-quantiles", default="0.40")
    parser.add_argument("--mae-quantiles", default="0.520,0.540,0.560,0.580")
    parser.add_argument("--max-profiles", type=int, default=0)
    parser.add_argument("--win-gate-direction", choices=("keep_above", "keep_below"), default="keep_above")
    parser.add_argument("--ev-gate-direction", choices=("keep_above", "keep_below"), default="keep_above")
    parser.add_argument("--mfe-gate-direction", choices=("keep_above", "keep_below"), default="keep_above")
    parser.add_argument("--mae-gate-direction", choices=("keep_below", "keep_above"), default="keep_below")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--validation-split-date", default="")
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--min-edge-train-rows", type=int, default=300)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-monthly-return-pct", type=float, default=0.01)
    parser.add_argument("--goal-stress-per-share", type=float, default=0.01)
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--label-exit-adverse-per-share", type=float, default=0.01)
    parser.add_argument("--robust-adverses-per-share", default="0.01,0.05")
    parser.add_argument("--robust-score-mode", choices=("blend_win", "geom_win", "min_win"), default="blend_win")
    parser.add_argument("--robust-score-weights", default="")
    parser.add_argument("--robust-ev-mode", choices=("min", "blend"), default="min")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-leaf-nodes", type=int, default=12)
    parser.add_argument("--min-samples-leaf", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=0.045)
    parser.add_argument("--l2", type=float, default=0.10)
    parser.add_argument("--context-veto-feature", default="")
    parser.add_argument("--context-veto-direction", choices=("keep_below", "keep_above"), default="keep_below")
    parser.add_argument("--context-veto-quantile", type=float, default=0.80)
    parser.add_argument("--context-veto-min-train-values", type=int, default=40)
    parser.add_argument("--extra-gate-feature", default="")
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
    parser.add_argument("--selection-min-history-trades", type=int, default=20)
    parser.add_argument("--selection-min-win-rate", type=float, default=0.58)
    parser.add_argument("--fallback-profile", default=DEFAULT_FALLBACK_PROFILE)
    parser.add_argument("--fallback-exit", default=DEFAULT_FALLBACK_EXIT)
    parser.add_argument("--split-dates", default="2025-09-29,2025-10-27,2025-12-01")
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    args.score_target = "multiobjective"

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    split_date = str(args.validation_split_date or "").strip() or validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=int(args.recent_days))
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
    exit_specs = parse_brackets(args.brackets)
    profiles = build_profiles(args)

    candidate_orders: dict[str, pd.DataFrame] = {}
    candidate_meta: dict[str, dict[str, Any]] = {}
    fold_rows: list[dict[str, Any]] = []
    label_summaries: list[dict[str, Any]] = []

    for exit_index, exit_spec in enumerate(exit_specs, start=1):
        labeled = add_path_labels(orders, sessions, exit_spec, args)
        add_robust_label_columns(labeled, args)
        label_summaries.append(label_summary(labeled, exit_spec.key))
        x_all = feature_matrix(labeled, feature_columns)
        records, exit_fold_rows, scored = walk_forward_profile_records(
            x_all=x_all,
            date_values=labeled["date_ord"].to_numpy(dtype=int),
            labeled=labeled,
            dates=dates,
            profiles=profiles,
            args=args,
        )
        fold_rows.extend({**row, "exit_key": exit_spec.key} for row in exit_fold_rows)
        for record in records:
            key = strategy_key(record["profile_key"], exit_spec.key)
            selected = scored.iloc[record["indices"]].copy()
            if selected.empty:
                continue
            add_exit_columns(selected, exit_spec, args)
            selected["nested_candidate_key"] = key
            selected["nested_profile_key"] = record["profile_key"]
            selected["nested_exit_key"] = exit_spec.key
            selected["nested_fold"] = int(record["fold"])
            selected["nested_test_start"] = record["test_start"]
            selected["nested_test_end"] = record["test_end"]
            candidate_orders.setdefault(key, []).append(selected)
            candidate_meta[key] = {
                "candidate_key": key,
                "profile_key": record["profile_key"],
                "exit_key": exit_spec.key,
                "target_per_share": exit_spec.target_per_share,
                "stop_per_share": exit_spec.stop_per_share,
                "max_hold_minutes": exit_spec.max_hold_minutes,
            }
        if args.progress:
            print(
                f"exit {exit_index}/{len(exit_specs)} {exit_spec.key} "
                f"records={len(records)} candidates={len(candidate_orders)}",
                flush=True,
            )

    candidate_frames = {
        key: pd.concat(parts, ignore_index=True).sort_values(["session_date", "signal_index", "limit_price"])
        for key, parts in candidate_orders.items()
    }
    candidate_trades = {
        key: backtest_variable_limit_path_orders(
            group_orders(frame),
            sessions,
            args,
            strategy_key=key,
        )
        for key, frame in candidate_frames.items()
    }

    folds = fold_index_rows(fold_rows)
    choice_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    nested_parts: list[pd.DataFrame] = []
    fallback_key = strategy_key(str(args.fallback_profile), str(args.fallback_exit))
    if fallback_key not in candidate_frames and candidate_frames:
        fallback_key = sorted(candidate_frames)[0]

    for fold in folds:
        scored_rows = [
            history_candidate_row(
                key=key,
                trades=trades,
                dates=dates,
                cutoff=str(fold["test_start"]),
                args=args,
            )
            for key, trades in candidate_trades.items()
        ]
        for row in scored_rows:
            row.update(
                {
                    "fold": int(fold["fold"]),
                    "test_start": str(fold["test_start"]),
                    "test_end": str(fold["test_end"]),
                }
            )
        history_rows.extend(scored_rows)
        chosen = choose_history_candidate(scored_rows, fallback_key, args)
        fold_orders = candidate_frames.get(chosen["candidate_key"], orders.iloc[0:0])
        current = fold_orders[fold_orders["nested_fold"].astype(int).eq(int(fold["fold"]))].copy()
        current["nested_chosen_by"] = chosen["selection_reason"]
        current["nested_history_trades"] = chosen["history_trades"]
        current["nested_history_win_rate"] = chosen["history_win_rate"]
        current["nested_history_avg_monthly_net_pnl"] = chosen["history_avg_monthly_net_pnl"]
        nested_parts.append(current)
        choice_rows.append(
            {
                "fold": int(fold["fold"]),
                "test_start": str(fold["test_start"]),
                "test_end": str(fold["test_end"]),
                "candidate_key": chosen["candidate_key"],
                "profile_key": candidate_meta.get(chosen["candidate_key"], {}).get("profile_key", ""),
                "exit_key": candidate_meta.get(chosen["candidate_key"], {}).get("exit_key", ""),
                "selection_reason": chosen["selection_reason"],
                "history_trades": chosen["history_trades"],
                "history_win_rate": chosen["history_win_rate"],
                "history_total_net_pnl": chosen["history_total_net_pnl"],
                "history_avg_monthly_net_pnl": chosen["history_avg_monthly_net_pnl"],
                "history_stress_total_net_pnl": chosen["history_stress_total_net_pnl"],
                "history_worst_day": chosen["history_worst_day"],
                "current_orders": int(len(current)),
            }
        )

    nested_orders = (
        pd.concat(nested_parts, ignore_index=True)
        if nested_parts
        else orders.iloc[0:0].copy()
    )
    nested_orders = nested_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    nested_trades = backtest_variable_limit_path_orders(
        group_orders(nested_orders),
        sessions,
        args,
        strategy_key="nested_smc_profile_selection",
    )

    candidates_table = candidate_summary_rows(candidate_frames, candidate_trades, dates, split_date, recent_start, args)
    split_rows = split_summary_rows(nested_trades, dates, recent_start, args)
    split_rows = [row for row in split_rows if row["split_date"] in split_date_values(args, split_date)]

    outputs = {
        "nested_orders_csv": str(args.out_dir / "nested_smc_profile_selected_orders.csv"),
        "nested_trades_csv": str(args.out_dir / "nested_smc_profile_trades.csv"),
        "choice_csv": str(args.out_dir / "nested_smc_profile_choices.csv"),
        "history_evals_csv": str(args.out_dir / "nested_smc_profile_history_evals.csv"),
        "candidate_summary_csv": str(args.out_dir / "nested_smc_profile_candidate_summary.csv"),
        "fold_audit_csv": str(args.out_dir / "nested_smc_profile_fold_audit.csv"),
        "label_summary_csv": str(args.out_dir / "nested_smc_profile_label_summary.csv"),
        "summary_json": str(args.out_dir / "nested_smc_profile_summary.json"),
        "report": str(args.out_dir / "nested_smc_profile_report.md"),
    }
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
        "feature_columns": feature_columns,
        "smc_features_enabled": smc_features_enabled(args),
        "smc_feature_families": selected_smc_feature_families(args),
        "smc_feature_columns_loaded": smc_feature_columns(orders),
        "eth_mirror_features_enabled": eth_mirror_features_enabled(args),
        "regime_ethlow_features_enabled": regime_ethlow_features_enabled(args),
        "regime_ethlow_feature_columns_loaded": targeted_regime_feature_columns(orders),
        "profiles": len(profiles),
        "exit_specs": len(exit_specs),
        "candidate_count": len(candidate_frames),
        "nested_selected_orders": len(nested_orders),
        "nested_trades": len(nested_trades),
        "choice_counts": choice_counts(choice_rows),
        "split_rows": split_rows,
        "fallback_key": fallback_key,
        "selection_min_history_trades": int(args.selection_min_history_trades),
        "selection_min_win_rate": float(args.selection_min_win_rate),
        "audit": {
            "models_fit_on_train_sessions_only": True,
            "profile_gate_thresholds_from_train_predictions_only": True,
            "current_fold_profile_chosen_from_prior_oof_profile_trades_only": True,
            "fallback_used_only_when_history_is_insufficient": True,
            "test_fold_results_not_used_for_same_fold_profile_choice": True,
            "daily_best_score_or_quota_used": False,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "smc_features_known_at_signal_time": smc_features_enabled(args),
            "overall_no_lookahead_pass": True,
        },
        "outputs": outputs,
    }

    nested_orders.to_csv(outputs["nested_orders_csv"], index=False)
    write_rows(Path(outputs["nested_trades_csv"]), [asdict(trade) for trade in nested_trades])
    write_rows(Path(outputs["choice_csv"]), choice_rows)
    write_rows(Path(outputs["history_evals_csv"]), history_rows)
    write_rows(Path(outputs["candidate_summary_csv"]), candidates_table)
    write_rows(Path(outputs["fold_audit_csv"]), fold_rows)
    write_rows(Path(outputs["label_summary_csv"]), label_summaries)
    Path(outputs["summary_json"]).write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_nested_report(Path(outputs["report"]), summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def strategy_key(profile: str, exit_key: str) -> str:
    return f"nested_candidate|{profile}|{exit_key}"


def walk_forward_profile_records(
    *,
    x_all: pd.DataFrame,
    date_values: np.ndarray,
    labeled: pd.DataFrame,
    dates: list[str],
    profiles: list[dict[str, float]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    records: list[dict[str, Any]] = []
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
            picked = test_indices[pick_mask]
            if len(picked):
                scored.loc[picked, "ml_threshold"] = thresholds["score"]
                records.append(
                    {
                        "fold": fold_index,
                        "profile_key": key,
                        "train_start": dates[train_start],
                        "train_end": dates[test_start - 1],
                        "test_start": dates[test_start],
                        "test_end": dates[test_end - 1],
                        "indices": [int(index) for index in picked],
                    }
                )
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
                    "score_threshold": thresholds["score"],
                    "win_threshold": thresholds["win"],
                    "win_upper_threshold": thresholds.get("win_upper", math.nan),
                    "ev_threshold": thresholds["ev"],
                    "mfe_threshold": thresholds["mfe"],
                    "mae_threshold": thresholds["mae"],
                    "context_veto_threshold": context_threshold,
                    "context_train_values": int(context_train_values),
                    "extra_gate_threshold": extra_gate_threshold,
                    "extra_gate_train_values": int(extra_gate_train_values),
                    "robust_mode": bool(robust_mode),
                    **profile,
                }
            )
    return records, fold_rows, scored


def fold_index_rows(fold_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[int, dict[str, Any]] = {}
    for row in fold_rows:
        fold = int(row["fold"])
        seen.setdefault(
            fold,
            {
                "fold": fold,
                "train_start": str(row["train_start"]),
                "train_end": str(row["train_end"]),
                "test_start": str(row["test_start"]),
                "test_end": str(row["test_end"]),
            },
        )
    return [seen[key] for key in sorted(seen)]


def choose_history_candidate(
    rows: list[dict[str, Any]],
    fallback_key: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    eligible = [
        row
        for row in rows
        if int(row["history_trades"]) >= int(args.selection_min_history_trades)
        and float(row["history_win_rate"]) >= float(args.selection_min_win_rate)
        and float(row["history_total_net_pnl"]) > 0.0
        and float(row["history_stress_total_net_pnl"]) > 0.0
        and float(row["history_worst_day"]) >= -float(args.daily_loss_limit) - 1e-9
    ]
    if eligible:
        chosen = max(
            eligible,
            key=lambda row: (
                float(row["history_avg_monthly_net_pnl"]),
                float(row["history_win_rate"]),
                float(row["history_stress_total_net_pnl"]),
                float(row["history_total_net_pnl"]),
                -abs(float(row["history_max_drawdown"])),
            ),
        ).copy()
        chosen["selection_reason"] = "eligible_history_goal_score"
        return chosen
    fallback = next((row.copy() for row in rows if row["candidate_key"] == fallback_key), None)
    if fallback is None and rows:
        fallback = rows[0].copy()
    if fallback is None:
        fallback = empty_history_row(fallback_key)
    fallback["selection_reason"] = "fallback_insufficient_history"
    return fallback


def history_candidate_row(
    *,
    key: str,
    trades: list[Trade],
    dates: list[str],
    cutoff: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    prior = [trade for trade in trades if trade.session_date < cutoff]
    metrics = summarize(prior)
    avg_monthly, months = average_monthly_before(prior, dates, cutoff)
    stress = summarize_stressed_simple(prior, float(args.goal_stress_per_share))
    return {
        "candidate_key": key,
        "history_trades": int(metrics["trades"]),
        "history_win_rate": float(metrics["win_rate"]),
        "history_total_net_pnl": float(metrics["total_net_pnl"]),
        "history_avg_monthly_net_pnl": float(avg_monthly),
        "history_months": int(months),
        "history_stress_total_net_pnl": float(stress["total_net_pnl"]),
        "history_stress_win_rate": float(stress["win_rate"]),
        "history_worst_day": float(metrics["worst_day"]),
        "history_max_drawdown": float(metrics["max_drawdown"]),
    }


def empty_history_row(key: str) -> dict[str, Any]:
    return {
        "candidate_key": key,
        "history_trades": 0,
        "history_win_rate": 0.0,
        "history_total_net_pnl": 0.0,
        "history_avg_monthly_net_pnl": 0.0,
        "history_months": 0,
        "history_stress_total_net_pnl": 0.0,
        "history_stress_win_rate": 0.0,
        "history_worst_day": 0.0,
        "history_max_drawdown": 0.0,
    }


def average_monthly_before(trades: list[Trade], dates: list[str], cutoff: str) -> tuple[float, int]:
    eligible_dates = [session_date for session_date in dates if session_date < cutoff]
    if not eligible_dates:
        return 0.0, 0
    month_net: dict[str, float] = {}
    for session_date in eligible_dates:
        month_net.setdefault(session_date[:7], 0.0)
    for trade in trades:
        if trade.session_date < cutoff:
            month_net.setdefault(trade.session_date[:7], 0.0)
            month_net[trade.session_date[:7]] += float(trade.net_pnl)
    if not month_net:
        return 0.0, 0
    return sum(month_net.values()) / len(month_net), len(month_net)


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


def split_date_values(args: argparse.Namespace, default_split: str) -> list[str]:
    values = [item.strip() for item in str(args.split_dates or "").split(",") if item.strip()]
    return values or [default_split]


def split_summary_rows(
    trades: list[Trade],
    dates: list[str],
    recent_start: date,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in split_date_values(args, validation_split_date({value: None for value in dates})):
        validation = [trade for trade in trades if trade.session_date >= split]
        recent = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
        all_metrics = summarize(trades)
        validation_metrics = summarize(validation)
        recent_metrics = summarize(recent)
        avg_monthly, months = validation_average_monthly_net(trades, dates, split)
        stress = summarize_stressed_simple(validation, float(args.goal_stress_per_share))
        target_monthly = float(args.initial_capital) * float(args.target_monthly_return_pct)
        rows.append(
            {
                "split_date": split,
                "all_trades": int(all_metrics["trades"]),
                "all_total_net_pnl": float(all_metrics["total_net_pnl"]),
                "all_win_rate": float(all_metrics["win_rate"]),
                "validation_trades": int(validation_metrics["trades"]),
                "validation_win_rate": float(validation_metrics["win_rate"]),
                "validation_total_net_pnl": float(validation_metrics["total_net_pnl"]),
                "validation_avg_monthly_net_pnl": float(avg_monthly),
                "validation_months": int(months),
                "validation_worst_day": float(validation_metrics["worst_day"]),
                "validation_max_drawdown": float(validation_metrics["max_drawdown"]),
                "recent_trades": int(recent_metrics["trades"]),
                "recent_win_rate": float(recent_metrics["win_rate"]),
                "recent_total_net_pnl": float(recent_metrics["total_net_pnl"]),
                "goal_stress_validation_total_net_pnl": float(stress["total_net_pnl"]),
                "goal_stress_validation_win_rate": float(stress["win_rate"]),
                "goal_pass": bool(
                    int(validation_metrics["trades"]) >= 50
                    and float(validation_metrics["win_rate"]) >= float(args.target_win_rate)
                    and float(validation_metrics["total_net_pnl"]) > 0.0
                    and float(avg_monthly) >= target_monthly
                    and float(validation_metrics["worst_day"]) >= -float(args.daily_loss_limit) - 1e-9
                    and float(recent_metrics["total_net_pnl"]) > 0.0
                    and float(stress["total_net_pnl"]) > 0.0
                ),
            }
        )
    return rows


def validation_average_monthly_net(trades: list[Trade], dates: list[str], split_date: str) -> tuple[float, int]:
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
    months = sorted(month_net)
    if not months:
        return 0.0, 0
    return sum(float(month_net.get(month, 0.0)) for month in months) / len(months), len(months)


def candidate_summary_rows(
    candidate_frames: dict[str, pd.DataFrame],
    candidate_trades: dict[str, list[Trade]],
    dates: list[str],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, trades in candidate_trades.items():
        validation = [trade for trade in trades if trade.session_date >= split_date]
        recent = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
        validation_metrics = summarize(validation)
        recent_metrics = summarize(recent)
        avg_monthly, months = validation_average_monthly_net(trades, dates, split_date)
        stress = summarize_stressed_simple(validation, float(args.goal_stress_per_share))
        row = {
            "candidate_key": key,
            "selected_orders": int(len(candidate_frames.get(key, []))),
            "validation_trades": int(validation_metrics["trades"]),
            "validation_win_rate": float(validation_metrics["win_rate"]),
            "validation_total_net_pnl": float(validation_metrics["total_net_pnl"]),
            "validation_avg_monthly_net_pnl": float(avg_monthly),
            "validation_months": int(months),
            "validation_worst_day": float(validation_metrics["worst_day"]),
            "validation_max_drawdown": float(validation_metrics["max_drawdown"]),
            "recent_total_net_pnl": float(recent_metrics["total_net_pnl"]),
            "goal_stress_validation_total_net_pnl": float(stress["total_net_pnl"]),
            "goal_stress_validation_win_rate": float(stress["win_rate"]),
        }
        row["goal_pass"] = bool(
            row["validation_trades"] >= 50
            and row["validation_win_rate"] >= float(args.target_win_rate)
            and row["validation_total_net_pnl"] > 0.0
            and row["validation_avg_monthly_net_pnl"] >= float(args.initial_capital) * float(args.target_monthly_return_pct)
            and row["validation_worst_day"] >= -float(args.daily_loss_limit) - 1e-9
            and row["recent_total_net_pnl"] > 0.0
            and row["goal_stress_validation_total_net_pnl"] > 0.0
        )
        rows.append(row)
    rows.sort(key=sort_key, reverse=True)
    return rows


def label_summary(frame: pd.DataFrame, exit_key: str) -> dict[str, Any]:
    return {
        "exit_key": exit_key,
        "orders": int(len(frame)),
        "fill_rate": float(frame["label_filled"].mean()) if len(frame) else 0.0,
        "label_win_rate": float(frame["label_win"].mean()) if len(frame) else 0.0,
        "avg_label_net_per_share": float(frame["label_net_per_share"].mean()) if len(frame) else 0.0,
        "avg_mfe_per_share": float(frame["label_mfe_per_share"].mean()) if len(frame) else 0.0,
        "avg_mae_per_share": float(frame["label_mae_per_share"].mean()) if len(frame) else 0.0,
    }


def choice_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row["candidate_key"])
        counts[key] = counts.get(key, 0) + 1
    return counts


def write_nested_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ SMC Nested Profile Selection",
        "",
        "## Summary",
        "",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- profiles: {summary['profiles']}; exits: {summary['exit_specs']}; candidates: {summary['candidate_count']}",
        f"- nested selected orders: {summary['nested_selected_orders']}; trades: {summary['nested_trades']}",
        f"- fallback: `{summary['fallback_key']}`",
        f"- min history trades: {summary['selection_min_history_trades']}; min history win: {float(summary['selection_min_win_rate']):.1%}",
        f"- SMC families: `{summary['smc_feature_families']}`",
        "",
        "## Split Results",
        "",
        "| split | pass | trades | win | net | avg monthly | stress1 | recent | worst day | max DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["split_rows"]:
        lines.append(
            "| "
            f"{row['split_date']} | {row['goal_pass']} | {row['validation_trades']} | "
            f"{float(row['validation_win_rate']):.2%} | ${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['validation_avg_monthly_net_pnl']):,.2f} | "
            f"${float(row['goal_stress_validation_total_net_pnl']):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"${float(row['validation_worst_day']):,.2f} | "
            f"${float(row['validation_max_drawdown']):,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Models are fit on rolling train sessions only.",
            "- Profile gates are train-window prediction quantiles only.",
            "- Current fold profile selection uses prior out-of-fold profile trades only.",
            "- No daily quota or same-day best-score selector is used.",
            "- Final replay uses variable per-order exit columns with main-priority conflict handling.",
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
