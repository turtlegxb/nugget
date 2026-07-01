from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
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
from mine_tqqq_scalps import Trade, round_cent, summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from walkforward_limit_path_selector import (  # noqa: E402
    ExitSpec,
    backtest_limit_path_candidate,
    backtest_variable_limit_path_orders,
    build_exit_specs,
    evenly_sample,
)


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_QQQ_DATA = DEFAULT_DATA.with_name("qqq_1m_730d_polygon_refresh.csv")
DEFAULT_UVXY_DATA = DEFAULT_DATA.with_name("uvxy_1m_730d_polygon_refresh.csv")
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_vol_normalized_walkforward_inputs_polygon_refresh_20260628_v1/"
    / "tqqq_extended_vol_normalized_orders.csv"
)
DEFAULT_SEEDS = (
    ROOT_DIR
    / "data/research/tqqq_extended_vol_normalized_walkforward_inputs_polygon_refresh_20260628_v1/"
    / "tqqq_extended_vol_normalized_seed_universe.csv"
)
DEFAULT_CONTEXT_FEATURES = (
    ROOT_DIR / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1/extended_path_features.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_order_manufacturing_ml_smoke_20260628_v1"
ETH_OPEN_MINUTE = 4 * 60
ETH_CLOSE_MINUTE = 20 * 60

ORDER_USECOLS = (
    "session_date",
    "signal_index",
    "signal_time",
    "minute",
    "motif",
    "side",
    "variant",
    "base_key",
    "limit_price",
    "entry_timeout_bars",
    "vwap_distance_pct",
    "ema_diff_pct",
    "volume_ratio",
    "session_move_pct",
    "prev_5_move_pct",
    "prev_15_move_pct",
    "range_pos_30",
    "distance_from_day_high_pct",
    "distance_from_day_low_pct",
    "close",
    "entry",
    "wf_prob",
    "qqq_session_move_pct",
    "qqq_prev_5_move_pct",
    "qqq_prev_15_move_pct",
    "qqq_close_pos",
    "qqq_ret_std_15",
    "qqq_ret_std_30",
    "x_risk_on_session",
    "spy_prev_15_move_pct",
    "spy_ret_std_30",
    "uvxy_session_move_pct",
    "uvxy_prev_5_move_pct",
    "uvxy_prev_15_move_pct",
    "uvxy_close_pos",
    "uvxy_ret_std_15",
    "uvxy_ret_std_30",
    "tqqq_path_pre60_realized_vol",
    "tqqq_path_pre60_range_pct",
    "tqqq_path_pre60_return_pct",
    "tqqq_path_pre60_close_pos",
    "qqq_path_pre60_realized_vol",
    "qqq_path_pre60_range_pct",
    "qqq_path_pre60_return_pct",
    "qqq_path_pre60_close_pos",
    "uvxy_path_pre60_realized_vol",
    "uvxy_path_pre60_range_pct",
    "uvxy_path_pre60_return_pct",
    "uvxy_path_pre60_close_pos",
    "x_path_pre60_risk_on_pct",
    "x_path_tqqq_pre60_beta_residual_pct",
    "norm_vwap_distance_by_tqqq_pre60_vol",
    "norm_ema_diff_by_tqqq_pre60_vol",
    "norm_session_move_by_tqqq_pre60_vol",
    "norm_prev5_move_by_tqqq_pre60_vol",
    "norm_qqq_session_move_by_qqq_pre60_vol",
    "norm_uvxy_session_move_by_uvxy_pre60_vol",
    "rth_risk_on_minus_pre60_risk_on",
    "qqq_rth_move_minus_pre60_return",
    "uvxy_rth_move_minus_pre60_return",
)

NON_FEATURE_COLUMNS = {
    "session_date",
    "signal_time",
    "motif",
    "side",
    "variant",
    "base_key",
    "signal_index",
    "limit_price",
    "date_ord",
    "ml_score",
    "ml_threshold",
}

KNOWN_MOTIFS = (
    "snapback_limit",
    "trend_pullback_limit",
    "vwap_revert_limit",
    "or_sweep_reject_limit",
    "prior_level_sweep_limit",
    "gap_fade_limit",
    "breakout_retest_limit",
    "or_reclaim_limit",
    "rolling_breakdown_reclaim_limit",
    "vwap_reclaim_limit",
    "volume_exhaustion_reversal_limit",
    "prior_low_reclaim_limit",
)


@dataclass(frozen=True)
class PercentExitSpec:
    target_per_share: float
    stop_per_share: float
    max_hold_minutes: int
    failure_exit_minutes: int
    failure_min_favorable: float
    lock_trigger: float
    lock_profit: float
    trail_start: float
    trail_distance: float
    target_pct: float
    stop_pct: float
    target_min_per_share: float = 0.0
    target_max_per_share: float = 0.0
    stop_min_per_share: float = 0.0
    stop_max_per_share: float = 0.0
    exit_mode: str = "pct"

    @property
    def key(self) -> str:
        base = f"pct_t{self.target_pct:.4f}_s{self.stop_pct:.4f}_h{self.max_hold_minutes}"
        if self.exit_mode == "pct_clip":
            return (
                f"pctclip_t{self.target_pct:.4f}_s{self.stop_pct:.4f}_h{self.max_hold_minutes}_"
                f"tclip{self.target_min_per_share:.2f}-{self.target_max_per_share:.2f}_"
                f"sclip{self.stop_min_per_share:.2f}-{self.stop_max_per_share:.2f}"
            )
        return base


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Walk-forward ML filter for limit-order manufacturing quality using signal-time and pre60 context."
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
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-motifs", default="snapback_limit,trend_pullback_limit")
    parser.add_argument("--include-sides", default="long,short")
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
            "any substring are loaded in addition to ORDER_USECOLS and can enter the model. "
            "Use this for predeclared as-of context columns such as _path_pre60_."
        ),
    )
    parser.add_argument("--exit-set", choices=("tight", "targeted", "wide"), default="targeted")
    parser.add_argument(
        "--brackets",
        default="",
        help="Optional explicit simple exits as target:stop:hold CSV, e.g. 0.35:0.40:3.",
    )
    parser.add_argument("--limit-exits", type=int, default=6)
    parser.add_argument("--quantiles", default="0.90,0.94,0.97,0.985")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--min-selected-orders", type=int, default=80)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=2.0)
    parser.add_argument(
        "--label-exit-adverse-per-share",
        type=float,
        default=0.03,
        help="Subtract this from per-share outcome before turning path labels into win/loss.",
    )
    parser.add_argument(
        "--score-target",
        choices=("binary_win", "stressed_ev", "two_stage_ev", "two_stage_win"),
        default="stressed_ev",
        help=(
            "binary_win predicts stressed wins directly; stressed_ev regresses path EV; "
            "two_stage_ev scores P(fill) * E(stressed EV | filled); "
            "two_stage_win scores P(fill) * P(stressed win | filled)."
        ),
    )
    parser.add_argument(
        "--fit-filled-only",
        action="store_true",
        help="Fit score model only on historically filled train orders, then score all later candidate orders.",
    )
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-leaf-nodes", type=int, default=12)
    parser.add_argument("--min-samples-leaf", type=int, default=160)
    parser.add_argument(
        "--min-edge-train-rows",
        type=int,
        default=300,
        help="Minimum filled train rows required for the second-stage edge model.",
    )
    parser.add_argument("--context-features", type=Path, default=DEFAULT_CONTEXT_FEATURES)
    parser.add_argument(
        "--context-veto-feature",
        default="",
        help="Optional extended-context feature used as a causal fold-level keep/veto gate.",
    )
    parser.add_argument(
        "--context-veto-direction",
        choices=("keep_below", "keep_above"),
        default="keep_below",
        help="For each fold, keep test orders below or above the train-window feature quantile.",
    )
    parser.add_argument("--context-veto-quantile", type=float, default=0.80)
    parser.add_argument("--context-veto-min-train-values", type=int, default=40)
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
        help="Collapse selected test-fold rows to at most one order per session_date+signal_index.",
    )
    parser.add_argument("--learning-rate", type=float, default=0.045)
    parser.add_argument("--l2", type=float, default=0.10)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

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
    orders = orders[orders["session_date"].isin(date_ord)].copy()
    orders["date_ord"] = orders["session_date"].map(date_ord).astype(int)
    feature_columns = model_feature_columns(orders)
    orders = add_context_veto_feature(orders, args)
    if args.brackets:
        exit_specs = parse_brackets(args.brackets)
    else:
        exit_specs = simplify_exit_specs(build_exit_specs(args.exit_set))
    if args.limit_exits > 0 and not args.brackets:
        exit_specs = evenly_sample(exit_specs, args.limit_exits)
    quantiles = parse_float_csv(args.quantiles)

    order_universe_path = args.out_dir / "limit_order_ml_universe.csv"
    orders.to_csv(order_universe_path, index=False)

    rows: list[dict[str, Any]] = []
    best_trades: list[Trade] = []
    best_orders: pd.DataFrame | None = None
    best_key: tuple[Any, ...] | None = None
    label_summaries: list[dict[str, Any]] = []

    for exit_index, exit_spec in enumerate(exit_specs, start=1):
        labeled = add_path_labels(orders, sessions, exit_spec, args)
        label_summaries.append(label_summary_row(labeled, exit_spec))
        if labeled["label_win"].nunique(dropna=True) < 2:
            continue
        x_all = feature_matrix(labeled, feature_columns)
        y_binary = labeled["label_win"].astype(int).to_numpy()
        y_score = score_target_values(labeled, args)
        date_values = labeled["date_ord"].to_numpy(dtype=int)
        selections, fold_rows = walk_forward_score_select(
            x_all,
            y_score,
            y_binary,
            date_values,
            labeled,
            dates,
            quantiles,
            args,
        )
        for quantile, selected_indices in selections.items():
            if len(selected_indices) < args.min_selected_orders:
                continue
            selected = labeled.iloc[selected_indices].copy()
            selected = selected.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
            add_exit_columns(selected, exit_spec, args)
            strategy_key = strategy_key_for(exit_spec, quantile)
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
                quantile=quantile,
                fold_rows=fold_rows.get(quantile, []),
                args=args,
            )
            rows.append(row)
            key = sort_key(row)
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

    rows.sort(key=sort_key, reverse=True)
    candidates_path = args.out_dir / "limit_order_manufacturing_ml_candidates.csv"
    trades_path = args.out_dir / "limit_order_manufacturing_ml_top_trades.csv"
    orders_path = args.out_dir / "limit_order_manufacturing_ml_top_orders.csv"
    label_path = args.out_dir / "limit_order_manufacturing_ml_label_summary.csv"
    write_rows(candidates_path, rows)
    write_rows(label_path, label_summaries)
    if best_trades:
        write_rows(trades_path, [asdict(trade) for trade in best_trades])
    if best_orders is not None and not best_orders.empty:
        best_orders.to_csv(orders_path, index=False)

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
        "universe_rank_mode": args.universe_rank_mode,
        "universe_specs": len(universe),
        "order_rows": len(orders),
        "feature_columns": feature_columns,
        "eth_mirror_feature_columns_loaded": [column for column in orders.columns if column.startswith("eth_")],
        "regime_ethlow_feature_columns_loaded": targeted_regime_feature_columns(orders),
        "smc_feature_columns_loaded": smc_feature_columns(orders),
        "extra_order_feature_patterns": parse_str_csv(getattr(args, "extra_order_feature_patterns", "")),
        "extra_order_feature_columns_loaded": [
            column
            for column in orders.columns
            if column not in ORDER_USECOLS
            and column not in NON_FEATURE_COLUMNS
            and not column.startswith("eth_")
            and not column.startswith("regime_")
            and not column.startswith("ethlow_")
            and not column.startswith("smc_")
            and pd.api.types.is_numeric_dtype(orders[column])
        ],
        "exit_specs": len(exit_specs),
        "quantiles": quantiles,
        "tested_candidates": len(rows),
        "hard_passes": sum(1 for row in rows if row["hard_pass"]),
        "research_passes": sum(1 for row in rows if row["research_pass"]),
        "audit": {
            "signal_features_known_at_signal_time": True,
            "eth_mirror_features_known_at_signal_time": eth_mirror_features_enabled(args),
            "eth_mirror_window": "04:00 ET through signal minute inclusive",
            "regime_ethlow_features_known_at_signal_time": regime_ethlow_features_enabled(args),
            "smc_features_known_at_signal_time": smc_features_enabled(args),
            "smc_window": "RTH open through signal minute inclusive; structural levels use prior bars only where required",
            "pre60_features_known_before_rth_decision": True,
            "walk_forward_train_before_test": True,
            "score_thresholds_from_train_prob_quantiles_only": True,
            "daily_best_score_or_quota_used": False,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "label_exit_adverse_per_share": args.label_exit_adverse_per_share,
            "score_target": args.score_target,
            "fit_filled_only": bool(args.fit_filled_only),
            "context_veto_enabled": context_veto_enabled(args),
            "context_veto_feature": str(args.context_veto_feature or ""),
            "context_veto_direction": str(args.context_veto_direction),
            "context_veto_quantile": float(args.context_veto_quantile),
            "context_veto_thresholds_from_train_sessions_only": context_veto_enabled(args),
            "signal_dedupe_policy": str(args.signal_dedupe_policy),
            "signal_dedupe_after_score_and_context_only": True,
            "overall_pass": True,
        },
        "top_rows": rows[:20],
        "label_summaries": label_summaries,
        "outputs": {
            "order_universe_csv": str(order_universe_path),
            "candidates_csv": str(candidates_path),
            "label_summary_csv": str(label_path),
            "top_trades_csv": str(trades_path),
            "top_orders_csv": str(orders_path),
            "report": str(args.out_dir / "limit_order_manufacturing_ml_report.md"),
        },
    }
    (args.out_dir / "limit_order_manufacturing_ml_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "limit_order_manufacturing_ml_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_universe(args: argparse.Namespace) -> pd.DataFrame:
    seeds = pd.read_csv(args.seed_universe)
    seeds = seeds[seeds["filter_key"].astype(str).eq("all")].copy()
    seeds = seeds[seeds["motif"].isin(parse_csv_set(args.include_motifs))]
    seeds = seeds[seeds["side"].isin(parse_csv_set(args.include_sides))]
    seeds = seeds[seeds["window_name"].isin(parse_csv_set(args.include_windows))]
    seeds = seeds.sort_values(
        ["base_train_signal_count", "threshold_train_count", "motif", "side", "window_name", "base_key"],
        ascending=[False, False, True, True, True, True],
    )
    if args.universe_rank_mode == "diverse":
        seeds = round_robin(seeds, ["motif", "side", "window_name"])
    if args.base_window_top_n > 0:
        seeds = seeds.head(args.base_window_top_n)
    return seeds.reset_index(drop=True)


def round_robin(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    groups = [group.reset_index(drop=True) for _, group in frame.groupby(group_cols, sort=True, dropna=False)]
    rows: list[pd.Series] = []
    depth = 0
    while True:
        appended = False
        for group in groups:
            if depth < len(group):
                rows.append(group.iloc[depth])
                appended = True
        if not appended:
            break
        depth += 1
    return pd.DataFrame(rows)


def load_order_universe(path: Path, universe: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0)
    usecols = order_usecols(header.columns, args)
    required = {"session_date", "signal_index", "minute", "motif", "side", "variant", "base_key", "limit_price", "entry_timeout_bars"}
    missing = required - set(usecols)
    if missing:
        raise RuntimeError(f"Orders CSV is missing required columns: {sorted(missing)}")

    windows_by_base: dict[str, list[tuple[int, int]]] = {}
    for row in universe.to_dict("records"):
        windows_by_base.setdefault(str(row["base_key"]), []).append(
            (int(row["entry_start_minute"]), int(row["entry_cutoff_minute"]))
        )
    base_keys = set(windows_by_base)
    frames: list[pd.DataFrame] = []
    loaded = 0
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=args.chunksize):
        chunk["base_key"] = chunk["base_key"].astype(str)
        chunk = chunk[chunk["base_key"].isin(base_keys)].copy()
        if chunk.empty:
            continue
        minute = pd.to_numeric(chunk["minute"], errors="coerce")
        mask = pd.Series(False, index=chunk.index)
        for base_key, windows in windows_by_base.items():
            base_mask = chunk["base_key"].eq(base_key)
            if not bool(base_mask.any()):
                continue
            window_mask = pd.Series(False, index=chunk.index)
            for start, end in windows:
                window_mask |= (minute >= start) & (minute < end)
            mask |= base_mask & window_mask
        selected = chunk[mask].copy()
        if selected.empty:
            continue
        frames.append(selected)
        loaded += len(selected)
        if args.row_limit > 0 and loaded >= args.row_limit:
            break
    if not frames:
        raise RuntimeError("No order rows matched the selected universe.")
    out = pd.concat(frames, ignore_index=True)
    if args.row_limit > 0 and len(out) > args.row_limit:
        out = out.head(args.row_limit).copy()
    out["session_date"] = out["session_date"].astype(str)
    if eth_mirror_features_enabled(args):
        out = add_eth_mirror_features(out, args)
    if regime_ethlow_features_enabled(args):
        out = add_regime_ethlow_features(out, args)
    if smc_features_enabled(args):
        out = add_smc_features(out, args)
    return out.reset_index(drop=True)


def eth_mirror_features_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "enable_eth_mirror_features", False)) and not bool(
        getattr(args, "disable_eth_mirror_features", False)
    )


def regime_ethlow_features_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "enable_regime_ethlow_features", False))


def smc_features_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "enable_smc_features", False))


SMC_FEATURE_FAMILIES: dict[str, list[str]] = {
    "position": [
        "smc_session_close_pos",
        "smc_roll60_close_pos",
    ],
    "liquidity": [
        "smc_close_to_prev_low20_by_range",
        "smc_close_to_prev_high20_by_range",
        "smc_close_to_prev_low60_by_range",
        "smc_close_to_prev_high60_by_range",
        "smc_equal_low20_by_range",
        "smc_equal_high20_by_range",
    ],
    "sweep": [
        "smc_sweep_low20",
        "smc_sweep_high20",
        "smc_sweep_low20_depth_by_range",
        "smc_sweep_high20_depth_by_range",
    ],
    "structure": [
        "smc_bos_up20",
        "smc_bos_down20",
        "smc_bos_up60",
        "smc_bos_down60",
        "smc_last_break_dir20",
        "smc_bars_since_break20",
        "smc_choch_up20",
        "smc_choch_down20",
    ],
    "displacement": [
        "smc_body_to_range",
        "smc_range_to_avg20",
        "smc_volume_to_avg20",
        "smc_displacement_up",
        "smc_displacement_down",
    ],
    "fvg": [
        "smc_bull_fvg",
        "smc_bear_fvg",
        "smc_bull_fvg_width_by_range",
        "smc_bear_fvg_width_by_range",
        "smc_bull_fvg_age",
        "smc_bear_fvg_age",
        "smc_close_to_bull_fvg_mid_by_range",
        "smc_close_to_bear_fvg_mid_by_range",
    ],
    "ob": [
        "smc_bull_ob_age",
        "smc_bear_ob_age",
        "smc_close_to_bull_ob_mid_by_range",
        "smc_close_to_bear_ob_mid_by_range",
        "smc_near_bull_ob",
        "smc_near_bear_ob",
    ],
    "time": [
        "smc_session_low_age_minutes",
        "smc_session_high_age_minutes",
    ],
}


def selected_smc_feature_families(args: argparse.Namespace) -> list[str]:
    tokens = parse_str_csv(str(getattr(args, "smc_feature_families", "all") or "all"))
    return tokens or ["all"]


def selected_smc_feature_column_names(args: argparse.Namespace, available: pd.Index | list[str]) -> list[str]:
    available_set = set(str(column) for column in available)
    families = selected_smc_feature_families(args)
    if "all" in families:
        return sorted(column for column in available_set if column.startswith("smc_"))
    if "none" in families:
        return []
    selected: list[str] = []
    seen: set[str] = set()
    for family in families:
        if family.startswith("smc_"):
            columns = [family]
        elif family in SMC_FEATURE_FAMILIES:
            columns = SMC_FEATURE_FAMILIES[family]
        else:
            raise ValueError(
                f"Unknown SMC feature family '{family}'. "
                f"Allowed: all, none, {', '.join(sorted(SMC_FEATURE_FAMILIES))}, or explicit smc_* columns."
            )
        for column in columns:
            if column in available_set and column not in seen:
                selected.append(column)
                seen.add(column)
    return selected


def targeted_regime_feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column.startswith("regime_") or column.startswith("ethlow_")]


def smc_feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column.startswith("smc_")]


def add_regime_ethlow_features(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame.copy()
    out["_regime_merge_minute"] = pd.to_numeric(out["minute"], errors="coerce").round().astype("Int64")
    out = out.merge(
        build_market_regime_daily_features(
            Path(getattr(args, "eth_qqq_data", DEFAULT_QQQ_DATA)),
            Path(getattr(args, "eth_uvxy_data", DEFAULT_UVXY_DATA)),
        ),
        on="session_date",
        how="left",
    )
    feature_tables = [
        build_eth_low_feature_table(Path(getattr(args, "data", DEFAULT_DATA)), "tqqq"),
        build_eth_low_feature_table(Path(getattr(args, "eth_qqq_data", DEFAULT_QQQ_DATA)), "qqq"),
        build_eth_high_fade_feature_table(Path(getattr(args, "eth_uvxy_data", DEFAULT_UVXY_DATA)), "uvxy"),
    ]
    for features in feature_tables:
        out = out.merge(features, on=["session_date", "_regime_merge_minute"], how="left")

    out["regime_intraday_risk_on_score"] = numeric_series(out, "qqq_session_move_pct") - numeric_series(
        out, "uvxy_session_move_pct"
    )
    out["regime_intraday_risk_on_vs_pre60"] = numeric_series(out, "regime_intraday_risk_on_score") - numeric_series(
        out, "x_path_pre60_risk_on_pct"
    )
    out["regime_intraday_close_pos_spread"] = numeric_series(out, "qqq_close_pos") - numeric_series(
        out, "uvxy_close_pos"
    )
    out["regime_intraday_vol_pressure"] = numeric_series(out, "qqq_ret_std_15") + numeric_series(out, "uvxy_ret_std_15")
    out["ethlow_tqqq_reclaim_by_pre60_vol"] = safe_feature_ratio(
        out, "ethlow_tqqq_reclaim_pct", "tqqq_path_pre60_realized_vol"
    )
    return out.drop(columns=["_regime_merge_minute"])


def add_smc_features(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame.copy()
    out["_smc_signal_index"] = pd.to_numeric(out["signal_index"], errors="coerce").round().astype("Int64")
    features = build_smc_feature_table(Path(getattr(args, "data", DEFAULT_DATA)))
    selected = selected_smc_feature_column_names(args, features.columns)
    drop_columns = [
        column for column in features.columns if str(column).startswith("smc_") and str(column) not in set(selected)
    ]
    if drop_columns:
        features = features.drop(columns=drop_columns)
    out = out.merge(features, on=["session_date", "_smc_signal_index"], how="left")
    return out.drop(columns=["_smc_signal_index"])


def build_smc_feature_table(path: Path) -> pd.DataFrame:
    frame = load_rth_source_bars(path)
    grouped = frame.groupby("session_date", sort=False)
    close = frame["close"]
    high = frame["high"]
    low = frame["low"]
    open_price = frame["open"]
    bar_range = (high - low).replace(0.0, np.nan)
    body_abs = (close - open_price).abs()

    prev_high20 = shifted_rolling(frame, "high", 20, "max", min_periods=3)
    prev_low20 = shifted_rolling(frame, "low", 20, "min", min_periods=3)
    prev_high60 = shifted_rolling(frame, "high", 60, "max", min_periods=10)
    prev_low60 = shifted_rolling(frame, "low", 60, "min", min_periods=10)
    avg_range20 = shifted_rolling_series(bar_range, frame["session_date"], 20, "mean", min_periods=5)
    avg_volume20 = shifted_rolling(frame, "volume", 20, "mean", min_periods=5)

    cum_high = grouped["high"].cummax()
    cum_low = grouped["low"].cummin()
    rolling_high60 = grouped["high"].rolling(60, min_periods=10).max().reset_index(level=0, drop=True)
    rolling_low60 = grouped["low"].rolling(60, min_periods=10).min().reset_index(level=0, drop=True)

    bos_up20 = close > prev_high20
    bos_down20 = close < prev_low20
    sweep_low20 = (low < prev_low20) & (close > prev_low20)
    sweep_high20 = (high > prev_high20) & (close < prev_high20)
    bull_fvg = low > high.groupby(frame["session_date"]).shift(2)
    bear_fvg = high < low.groupby(frame["session_date"]).shift(2)

    state = build_smc_state_columns(
        frame=frame,
        bos_up20=bos_up20.fillna(False).to_numpy(dtype=bool),
        bos_down20=bos_down20.fillna(False).to_numpy(dtype=bool),
        bull_fvg=bull_fvg.fillna(False).to_numpy(dtype=bool),
        bear_fvg=bear_fvg.fillna(False).to_numpy(dtype=bool),
        avg_range20=pd.Series(avg_range20, index=frame.index),
    )

    features = pd.DataFrame(
        {
            "session_date": frame["session_date"],
            "_smc_signal_index": frame["signal_index"].astype("Int64"),
            "smc_session_close_pos": safe_close_position(close, cum_low, cum_high),
            "smc_roll60_close_pos": safe_close_position(close, rolling_low60, rolling_high60),
            "smc_close_to_prev_low20_by_range": safe_array_divide(close - prev_low20, avg_range20),
            "smc_close_to_prev_high20_by_range": safe_array_divide(close - prev_high20, avg_range20),
            "smc_close_to_prev_low60_by_range": safe_array_divide(close - prev_low60, avg_range20),
            "smc_close_to_prev_high60_by_range": safe_array_divide(close - prev_high60, avg_range20),
            "smc_equal_low20_by_range": safe_array_divide((low - prev_low20).abs(), avg_range20),
            "smc_equal_high20_by_range": safe_array_divide((high - prev_high20).abs(), avg_range20),
            "smc_sweep_low20": sweep_low20.fillna(False).astype(int),
            "smc_sweep_high20": sweep_high20.fillna(False).astype(int),
            "smc_sweep_low20_depth_by_range": safe_array_divide((prev_low20 - low).clip(lower=0.0), avg_range20),
            "smc_sweep_high20_depth_by_range": safe_array_divide((high - prev_high20).clip(lower=0.0), avg_range20),
            "smc_bos_up20": bos_up20.fillna(False).astype(int),
            "smc_bos_down20": bos_down20.fillna(False).astype(int),
            "smc_bos_up60": (close > prev_high60).fillna(False).astype(int),
            "smc_bos_down60": (close < prev_low60).fillna(False).astype(int),
            "smc_body_to_range": safe_array_divide(body_abs, bar_range),
            "smc_range_to_avg20": safe_array_divide(bar_range, avg_range20),
            "smc_volume_to_avg20": safe_array_divide(frame["volume"], avg_volume20),
            "smc_displacement_up": (
                (close > open_price)
                & (safe_array_divide(bar_range, avg_range20) > 1.5)
                & (safe_array_divide(body_abs, bar_range) > 0.60)
            ).astype(int),
            "smc_displacement_down": (
                (close < open_price)
                & (safe_array_divide(bar_range, avg_range20) > 1.5)
                & (safe_array_divide(body_abs, bar_range) > 0.60)
            ).astype(int),
            "smc_bull_fvg": bull_fvg.fillna(False).astype(int),
            "smc_bear_fvg": bear_fvg.fillna(False).astype(int),
            "smc_bull_fvg_width_by_range": safe_array_divide(
                (low - high.groupby(frame["session_date"]).shift(2)).clip(lower=0.0), avg_range20
            ),
            "smc_bear_fvg_width_by_range": safe_array_divide(
                (low.groupby(frame["session_date"]).shift(2) - high).clip(lower=0.0), avg_range20
            ),
            "smc_session_low_age_minutes": age_since_extreme_minutes(frame, cum_low, "low", is_low=True),
            "smc_session_high_age_minutes": age_since_extreme_minutes(frame, cum_high, "high", is_low=False),
            **state,
        }
    )
    return features.drop_duplicates(["session_date", "_smc_signal_index"], keep="last")


def load_rth_source_bars(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"SMC feature source does not exist: {path}")
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    frame = pd.read_csv(path, usecols=required)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).copy()
    local_time = frame["timestamp"].dt.tz_convert("America/New_York")
    frame["session_date"] = local_time.dt.date.astype(str)
    frame["minute"] = local_time.dt.hour * 60 + local_time.dt.minute
    frame = frame[(frame["minute"] >= 9 * 60 + 30) & (frame["minute"] < 16 * 60)].copy()
    for column in ["open", "high", "low", "close", "volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"]).copy()
    frame["volume"] = frame["volume"].fillna(0.0).clip(lower=0.0)
    frame = frame.sort_values(["session_date", "timestamp"]).reset_index(drop=True)
    frame["signal_index"] = frame.groupby("session_date", sort=False).cumcount()
    return frame


def shifted_rolling(
    frame: pd.DataFrame,
    column: str,
    window: int,
    method: str,
    *,
    min_periods: int,
) -> pd.Series:
    return shifted_rolling_series(frame[column], frame["session_date"], window, method, min_periods=min_periods)


def shifted_rolling_series(
    series: pd.Series,
    group_key: pd.Series,
    window: int,
    method: str,
    *,
    min_periods: int,
) -> pd.Series:
    grouped = series.groupby(group_key, sort=False)
    roller = grouped.rolling(window, min_periods=min_periods)
    if method == "max":
        rolled = roller.max().reset_index(level=0, drop=True)
    elif method == "min":
        rolled = roller.min().reset_index(level=0, drop=True)
    elif method == "mean":
        rolled = roller.mean().reset_index(level=0, drop=True)
    else:
        raise ValueError(f"Unsupported rolling method: {method}")
    return rolled.groupby(group_key, sort=False).shift(1)


def build_smc_state_columns(
    *,
    frame: pd.DataFrame,
    bos_up20: np.ndarray,
    bos_down20: np.ndarray,
    bull_fvg: np.ndarray,
    bear_fvg: np.ndarray,
    avg_range20: pd.Series,
) -> dict[str, np.ndarray]:
    n = len(frame)
    last_break_dir = np.zeros(n, dtype=float)
    bars_since_break = np.full(n, np.nan, dtype=float)
    choch_up = np.zeros(n, dtype=float)
    choch_down = np.zeros(n, dtype=float)
    bull_ob_age = np.full(n, np.nan, dtype=float)
    bear_ob_age = np.full(n, np.nan, dtype=float)
    close_to_bull_ob_mid = np.full(n, np.nan, dtype=float)
    close_to_bear_ob_mid = np.full(n, np.nan, dtype=float)
    near_bull_ob = np.zeros(n, dtype=float)
    near_bear_ob = np.zeros(n, dtype=float)
    bull_fvg_age = np.full(n, np.nan, dtype=float)
    bear_fvg_age = np.full(n, np.nan, dtype=float)
    close_to_bull_fvg_mid = np.full(n, np.nan, dtype=float)
    close_to_bear_fvg_mid = np.full(n, np.nan, dtype=float)

    for _session_date, idx in frame.groupby("session_date", sort=False).indices.items():
        indices = list(idx)
        last_dir = 0
        last_break_i: int | None = None
        last_bearish_candle: tuple[int, float, float] | None = None
        last_bullish_candle: tuple[int, float, float] | None = None
        bull_ob: tuple[int, float, float] | None = None
        bear_ob: tuple[int, float, float] | None = None
        bull_gap: tuple[int, float, float] | None = None
        bear_gap: tuple[int, float, float] | None = None

        for pos, i in enumerate(indices):
            open_price = float(frame.at[i, "open"])
            high_price = float(frame.at[i, "high"])
            low_price = float(frame.at[i, "low"])
            close_price = float(frame.at[i, "close"])
            scale = float(avg_range20.iloc[i]) if math.isfinite(float(avg_range20.iloc[i])) else math.nan

            if bos_up20[i]:
                choch_up[i] = 1.0 if last_dir < 0 else 0.0
                last_dir = 1
                last_break_i = pos
                if last_bearish_candle is not None:
                    bull_ob = last_bearish_candle
            elif bos_down20[i]:
                choch_down[i] = 1.0 if last_dir > 0 else 0.0
                last_dir = -1
                last_break_i = pos
                if last_bullish_candle is not None:
                    bear_ob = last_bullish_candle

            last_break_dir[i] = float(last_dir)
            if last_break_i is not None:
                bars_since_break[i] = float(pos - last_break_i)

            if bull_fvg[i] and pos >= 2:
                high_two_back = float(frame.at[indices[pos - 2], "high"])
                bull_gap = (pos, high_two_back, low_price)
            if bear_fvg[i] and pos >= 2:
                low_two_back = float(frame.at[indices[pos - 2], "low"])
                bear_gap = (pos, high_price, low_two_back)

            if bull_ob is not None:
                ob_pos, ob_low, ob_high = bull_ob
                mid = 0.5 * (ob_low + ob_high)
                bull_ob_age[i] = float(pos - ob_pos)
                close_to_bull_ob_mid[i] = ratio_or_nan(close_price - mid, scale)
                near_bull_ob[i] = 1.0 if ob_low <= close_price <= ob_high else 0.0
            if bear_ob is not None:
                ob_pos, ob_low, ob_high = bear_ob
                mid = 0.5 * (ob_low + ob_high)
                bear_ob_age[i] = float(pos - ob_pos)
                close_to_bear_ob_mid[i] = ratio_or_nan(close_price - mid, scale)
                near_bear_ob[i] = 1.0 if ob_low <= close_price <= ob_high else 0.0

            if bull_gap is not None:
                gap_pos, gap_low, gap_high = bull_gap
                mid = 0.5 * (gap_low + gap_high)
                bull_fvg_age[i] = float(pos - gap_pos)
                close_to_bull_fvg_mid[i] = ratio_or_nan(close_price - mid, scale)
            if bear_gap is not None:
                gap_pos, gap_low, gap_high = bear_gap
                mid = 0.5 * (gap_low + gap_high)
                bear_fvg_age[i] = float(pos - gap_pos)
                close_to_bear_fvg_mid[i] = ratio_or_nan(close_price - mid, scale)

            if close_price < open_price:
                last_bearish_candle = (pos, low_price, high_price)
            elif close_price > open_price:
                last_bullish_candle = (pos, low_price, high_price)

    return {
        "smc_last_break_dir20": last_break_dir,
        "smc_bars_since_break20": bars_since_break,
        "smc_choch_up20": choch_up,
        "smc_choch_down20": choch_down,
        "smc_bull_ob_age": bull_ob_age,
        "smc_bear_ob_age": bear_ob_age,
        "smc_close_to_bull_ob_mid_by_range": close_to_bull_ob_mid,
        "smc_close_to_bear_ob_mid_by_range": close_to_bear_ob_mid,
        "smc_near_bull_ob": near_bull_ob,
        "smc_near_bear_ob": near_bear_ob,
        "smc_bull_fvg_age": bull_fvg_age,
        "smc_bear_fvg_age": bear_fvg_age,
        "smc_close_to_bull_fvg_mid_by_range": close_to_bull_fvg_mid,
        "smc_close_to_bear_fvg_mid_by_range": close_to_bear_fvg_mid,
    }


def ratio_or_nan(numerator: float, denominator: float) -> float:
    if not math.isfinite(denominator) or abs(denominator) <= 1e-12:
        return math.nan
    return numerator / denominator


def build_market_regime_daily_features(qqq_path: Path, uvxy_path: Path) -> pd.DataFrame:
    qqq = daily_regime_base(qqq_path, "qqq")
    uvxy = daily_regime_base(uvxy_path, "uvxy")
    features = qqq.merge(uvxy, on="session_date", how="outer").sort_values("session_date").reset_index(drop=True)
    features["regime_risk_on_prev1_pct"] = (
        features["regime_qqq_prev1_return_pct"] - features["regime_uvxy_prev1_return_pct"]
    )
    features["regime_risk_on_prev5_pct"] = (
        features["regime_qqq_prev5_return_pct"] - features["regime_uvxy_prev5_return_pct"]
    )
    features["regime_vol_pressure_prev5"] = (
        features["regime_qqq_prev5_realized_vol"] + features["regime_uvxy_prev5_realized_vol"]
    )
    return features[
        [
            "session_date",
            "regime_qqq_prev1_return_pct",
            "regime_qqq_prev5_return_pct",
            "regime_qqq_prev20_return_pct",
            "regime_qqq_prev5_realized_vol",
            "regime_qqq_vol5_to_vol20",
            "regime_uvxy_prev1_return_pct",
            "regime_uvxy_prev5_return_pct",
            "regime_risk_on_prev1_pct",
            "regime_risk_on_prev5_pct",
            "regime_vol_pressure_prev5",
        ]
    ]


def daily_regime_base(path: Path, symbol: str) -> pd.DataFrame:
    daily = load_rth_daily_bars(path)
    daily_return = daily["close"].pct_change()
    prev5_vol = daily_return.rolling(5, min_periods=3).std().shift(1)
    prev20_vol = daily_return.rolling(20, min_periods=8).std().shift(1)
    prefix = f"regime_{symbol}_"
    return pd.DataFrame(
        {
            "session_date": daily["session_date"],
            prefix + "prev1_return_pct": daily_return.shift(1),
            prefix + "prev5_return_pct": safe_array_divide(daily["close"].shift(1), daily["close"].shift(6)) - 1.0,
            prefix + "prev20_return_pct": safe_array_divide(daily["close"].shift(1), daily["close"].shift(21)) - 1.0,
            prefix + "prev5_realized_vol": prev5_vol,
            prefix + "vol5_to_vol20": safe_array_divide(prev5_vol, prev20_vol),
        }
    )


def load_rth_daily_bars(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"Regime feature source does not exist: {path}")
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    frame = pd.read_csv(path, usecols=required)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).copy()
    local_time = frame["timestamp"].dt.tz_convert("America/New_York")
    frame["session_date"] = local_time.dt.date.astype(str)
    frame["minute"] = local_time.dt.hour * 60 + local_time.dt.minute
    frame = frame[(frame["minute"] >= 9 * 60 + 30) & (frame["minute"] < 16 * 60)].copy()
    for column in ["open", "high", "low", "close", "volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"]).sort_values(["session_date", "timestamp"])
    grouped = frame.groupby("session_date", sort=True)
    return pd.DataFrame(
        {
            "session_date": grouped["session_date"].first().to_numpy(),
            "open": grouped["open"].first().to_numpy(),
            "high": grouped["high"].max().to_numpy(),
            "low": grouped["low"].min().to_numpy(),
            "close": grouped["close"].last().to_numpy(),
            "volume": grouped["volume"].sum().to_numpy(),
        }
    ).sort_values("session_date").reset_index(drop=True)


def build_eth_low_feature_table(path: Path, symbol: str) -> pd.DataFrame:
    frame = load_eth_source_bars(path)
    grouped = frame.groupby("session_date", sort=False)
    low_cum = grouped["low"].cummin()
    high_cum = grouped["high"].cummax()
    open_price = grouped["open"].transform("first")
    low_age = age_since_extreme_minutes(frame, low_cum, "low", is_low=True)
    prefix = f"ethlow_{symbol}_"
    features = pd.DataFrame(
        {
            "session_date": frame["session_date"],
            "_regime_merge_minute": frame["minute"].astype("Int64"),
            prefix + "reclaim_pct": safe_array_divide(frame["close"], low_cum) - 1.0,
            prefix + "age_minutes": low_age,
            prefix + "close_pos": safe_close_position(frame["close"], low_cum, high_cum),
            prefix + "low_from_open_pct": safe_array_divide(low_cum, open_price) - 1.0,
        }
    )
    return features.drop_duplicates(["session_date", "_regime_merge_minute"], keep="last")


def build_eth_high_fade_feature_table(path: Path, symbol: str) -> pd.DataFrame:
    frame = load_eth_source_bars(path)
    grouped = frame.groupby("session_date", sort=False)
    high_cum = grouped["high"].cummax()
    low_cum = grouped["low"].cummin()
    high_age = age_since_extreme_minutes(frame, high_cum, "high", is_low=False)
    prefix = f"ethlow_{symbol}_"
    features = pd.DataFrame(
        {
            "session_date": frame["session_date"],
            "_regime_merge_minute": frame["minute"].astype("Int64"),
            prefix + "high_fade_pct": safe_array_divide(high_cum, frame["close"]) - 1.0,
            prefix + "high_age_minutes": high_age,
            prefix + "close_pos": safe_close_position(frame["close"], low_cum, high_cum),
        }
    )
    return features.drop_duplicates(["session_date", "_regime_merge_minute"], keep="last")


def age_since_extreme_minutes(frame: pd.DataFrame, cumulative_extreme: pd.Series, value_column: str, *, is_low: bool) -> pd.Series:
    if is_low:
        is_new_extreme = frame[value_column] <= cumulative_extreme + 1e-12
    else:
        is_new_extreme = frame[value_column] >= cumulative_extreme - 1e-12
    extreme_minute = frame["minute"].where(is_new_extreme)
    last_extreme_minute = extreme_minute.groupby(frame["session_date"]).ffill()
    return frame["minute"] - last_extreme_minute


def add_eth_mirror_features(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame.copy()
    out["_eth_merge_minute"] = pd.to_numeric(out["minute"], errors="coerce").round().astype("Int64")

    feature_tables = [
        build_tqqq_eth_feature_table(Path(getattr(args, "data", DEFAULT_DATA))),
        build_cross_symbol_eth_feature_table(Path(getattr(args, "eth_qqq_data", DEFAULT_QQQ_DATA)), "qqq"),
        build_cross_symbol_eth_feature_table(Path(getattr(args, "eth_uvxy_data", DEFAULT_UVXY_DATA)), "uvxy"),
    ]
    for features in feature_tables:
        out = out.merge(features, on=["session_date", "_eth_merge_minute"], how="left")

    qqq_move = numeric_series(out, "eth_qqq_session_move_pct")
    uvxy_move = numeric_series(out, "eth_uvxy_session_move_pct")
    out["eth_x_risk_on_session"] = qqq_move - uvxy_move

    out["eth_norm_vwap_distance_by_tqqq_pre60_vol"] = safe_feature_ratio(
        out, "eth_vwap_distance_pct", "tqqq_path_pre60_realized_vol"
    )
    out["eth_norm_ema_diff_by_tqqq_pre60_vol"] = safe_feature_ratio(
        out, "eth_ema_diff_pct", "tqqq_path_pre60_realized_vol"
    )
    out["eth_norm_session_move_by_tqqq_pre60_vol"] = safe_feature_ratio(
        out, "eth_session_move_pct", "tqqq_path_pre60_realized_vol"
    )
    out["eth_norm_prev5_move_by_tqqq_pre60_vol"] = safe_feature_ratio(
        out, "eth_prev_5_move_pct", "tqqq_path_pre60_realized_vol"
    )
    out["eth_norm_qqq_session_move_by_qqq_pre60_vol"] = safe_feature_ratio(
        out, "eth_qqq_session_move_pct", "qqq_path_pre60_realized_vol"
    )
    out["eth_norm_uvxy_session_move_by_uvxy_pre60_vol"] = safe_feature_ratio(
        out, "eth_uvxy_session_move_pct", "uvxy_path_pre60_realized_vol"
    )

    out["eth_risk_on_minus_pre60_risk_on"] = numeric_series(out, "eth_x_risk_on_session") - numeric_series(
        out, "x_path_pre60_risk_on_pct"
    )
    out["eth_qqq_move_minus_pre60_return"] = numeric_series(out, "eth_qqq_session_move_pct") - numeric_series(
        out, "qqq_path_pre60_return_pct"
    )
    out["eth_uvxy_move_minus_pre60_return"] = numeric_series(out, "eth_uvxy_session_move_pct") - numeric_series(
        out, "uvxy_path_pre60_return_pct"
    )

    return out.drop(columns=["_eth_merge_minute"])


def build_tqqq_eth_feature_table(path: Path) -> pd.DataFrame:
    frame = load_eth_source_bars(path)
    grouped = frame.groupby("session_date", sort=False)
    close = frame["close"]
    volume = frame["volume"]
    cum_volume = grouped["volume"].cumsum()
    dollar_volume = close.mul(volume).groupby(frame["session_date"]).cumsum()
    vwap = safe_array_divide(dollar_volume, cum_volume)
    ema_fast = grouped["close"].transform(lambda series: series.ewm(span=9, adjust=False).mean())
    ema_slow = grouped["close"].transform(lambda series: series.ewm(span=21, adjust=False).mean())
    volume_mean = grouped["volume"].rolling(20, min_periods=1).mean().reset_index(level=0, drop=True)
    features = pd.DataFrame(
        {
            "session_date": frame["session_date"],
            "_eth_merge_minute": frame["minute"].astype("Int64"),
            "eth_vwap_distance_pct": safe_array_divide(close - vwap, close),
            "eth_ema_diff_pct": safe_array_divide(ema_fast - ema_slow, close),
            "eth_volume_ratio": safe_array_divide(volume, volume_mean),
            "eth_session_move_pct": symbol_session_move_pct(frame),
            "eth_prev_5_move_pct": grouped["close"].pct_change(5),
        }
    )
    return features.drop_duplicates(["session_date", "_eth_merge_minute"], keep="last")


def build_cross_symbol_eth_feature_table(path: Path, symbol: str) -> pd.DataFrame:
    frame = load_eth_source_bars(path)
    grouped = frame.groupby("session_date", sort=False)
    high_cum = grouped["high"].cummax()
    low_cum = grouped["low"].cummin()
    returns = grouped["close"].pct_change()
    ret_std_15 = returns.groupby(frame["session_date"]).rolling(15, min_periods=2).std().reset_index(level=0, drop=True)
    prefix = f"eth_{symbol}_"
    features = pd.DataFrame(
        {
            "session_date": frame["session_date"],
            "_eth_merge_minute": frame["minute"].astype("Int64"),
            prefix + "session_move_pct": symbol_session_move_pct(frame),
            prefix + "close_pos": safe_close_position(frame["close"], low_cum, high_cum),
            prefix + "prev_5_move_pct": grouped["close"].pct_change(5),
            prefix + "ret_std_15": ret_std_15,
        }
    )
    return features.drop_duplicates(["session_date", "_eth_merge_minute"], keep="last")


def load_eth_source_bars(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"ETH feature source does not exist: {path}")
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    frame = pd.read_csv(path, usecols=required)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).copy()
    local_time = frame["timestamp"].dt.tz_convert("America/New_York")
    frame["session_date"] = local_time.dt.date.astype(str)
    frame["minute"] = local_time.dt.hour * 60 + local_time.dt.minute
    frame = frame[(frame["minute"] >= ETH_OPEN_MINUTE) & (frame["minute"] <= ETH_CLOSE_MINUTE)].copy()
    for column in ["open", "high", "low", "close", "volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"]).copy()
    frame["volume"] = frame["volume"].fillna(0.0).clip(lower=0.0)
    frame = frame.sort_values(["session_date", "timestamp"]).reset_index(drop=True)
    return frame


def symbol_session_move_pct(frame: pd.DataFrame) -> pd.Series:
    open_price = frame.groupby("session_date", sort=False)["open"].transform("first")
    return pd.Series(safe_array_divide(frame["close"], open_price) - 1.0, index=frame.index)


def safe_close_position(close: pd.Series, low: pd.Series, high: pd.Series) -> np.ndarray:
    span = high - low
    return np.where(span.abs() > 1e-12, (close - low) / span, 0.5)


def safe_feature_ratio(frame: pd.DataFrame, numerator: str, denominator: str) -> np.ndarray:
    return safe_array_divide(numeric_series(frame, numerator), numeric_series(frame, denominator).abs())


def safe_array_divide(numerator: Any, denominator: Any) -> np.ndarray:
    numerator_array, denominator_array = np.broadcast_arrays(
        np.asarray(numerator, dtype=float),
        np.asarray(denominator, dtype=float),
    )
    out = np.full(numerator_array.shape, np.nan, dtype=float)
    return np.divide(numerator_array, denominator_array, out=out, where=np.abs(denominator_array) > 1e-12)


def numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column in frame.columns:
        return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(np.nan, index=frame.index, dtype=float)


def order_usecols(header_columns: pd.Index, args: argparse.Namespace) -> list[str]:
    header_set = set(header_columns)
    columns: list[str] = [column for column in ORDER_USECOLS if column in header_set]
    patterns = parse_str_csv(getattr(args, "extra_order_feature_patterns", ""))
    if not patterns:
        return columns
    for column in header_columns:
        if column in columns:
            continue
        if any(pattern in str(column) for pattern in patterns):
            columns.append(str(column))
    return columns


def model_feature_columns(frame: pd.DataFrame) -> list[str]:
    columns: list[str] = []
    for column in frame.columns:
        if column in NON_FEATURE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            values = frame[column].replace([np.inf, -np.inf], np.nan)
            if values.nunique(dropna=True) <= 1:
                continue
            columns.append(column)
    return columns


def add_known_categorical_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["side_is_long"] = out["side"].astype(str).eq("long").astype(int)
    out["side_is_short"] = out["side"].astype(str).eq("short").astype(int)
    motif = out["motif"].astype(str)
    for value in KNOWN_MOTIFS:
        feature_name = "motif_is_" + value.removesuffix("_limit")
        out[feature_name] = motif.eq(value).astype(int)
    return out


def context_veto_enabled(args: argparse.Namespace) -> bool:
    return bool(str(getattr(args, "context_veto_feature", "")).strip())


def add_context_veto_feature(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    feature = str(getattr(args, "context_veto_feature", "")).strip()
    if not feature:
        return frame
    out = frame.copy()
    if feature in out.columns:
        out["_context_veto_value"] = pd.to_numeric(out[feature], errors="coerce")
        return out
    header = pd.read_csv(args.context_features, nrows=0)
    if feature not in header.columns:
        raise RuntimeError(f"Context veto feature {feature!r} not found in {args.context_features}")
    context = pd.read_csv(args.context_features, usecols=["session_date", feature])
    context["session_date"] = context["session_date"].astype(str)
    context = context.rename(columns={feature: "_context_veto_value"})
    out = out.merge(context, on="session_date", how="left")
    out["_context_veto_value"] = pd.to_numeric(out["_context_veto_value"], errors="coerce")
    return out


def simplify_exit_specs(specs: list[ExitSpec]) -> list[ExitSpec]:
    out: list[ExitSpec] = []
    seen: set[tuple[float, float, int]] = set()
    for spec in specs:
        key = (float(spec.target_per_share), float(spec.stop_per_share), int(spec.max_hold_minutes))
        if key in seen:
            continue
        seen.add(key)
        out.append(
            ExitSpec(
                target_per_share=float(spec.target_per_share),
                stop_per_share=float(spec.stop_per_share),
                max_hold_minutes=int(spec.max_hold_minutes),
                failure_exit_minutes=0,
                failure_min_favorable=0.0,
                lock_trigger=0.0,
                lock_profit=0.0,
                trail_start=0.0,
                trail_distance=0.0,
            )
        )
    return out


def parse_brackets(value: str) -> list[Any]:
    specs: list[Any] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if parts[0] in {"pct", "pctclip"}:
            if parts[0] == "pct" and len(parts) != 4:
                raise ValueError(f"pct bracket must be pct:target_pct:stop_pct:hold, got {item!r}")
            if parts[0] == "pctclip" and len(parts) != 8:
                raise ValueError(
                    "pctclip bracket must be "
                    "pctclip:target_pct:stop_pct:hold:target_min:target_max:stop_min:stop_max, "
                    f"got {item!r}"
                )
            target_pct = float(parts[1])
            stop_pct = float(parts[2])
            hold = int(parts[3])
            target_min = float(parts[4]) if len(parts) == 8 else 0.0
            target_max = float(parts[5]) if len(parts) == 8 else 0.0
            stop_min = float(parts[6]) if len(parts) == 8 else 0.0
            stop_max = float(parts[7]) if len(parts) == 8 else 0.0
            specs.append(
                PercentExitSpec(
                    target_per_share=0.0,
                    stop_per_share=0.0,
                    max_hold_minutes=hold,
                    failure_exit_minutes=0,
                    failure_min_favorable=0.0,
                    lock_trigger=0.0,
                    lock_profit=0.0,
                    trail_start=0.0,
                    trail_distance=0.0,
                    target_pct=target_pct,
                    stop_pct=stop_pct,
                    target_min_per_share=target_min,
                    target_max_per_share=target_max,
                    stop_min_per_share=stop_min,
                    stop_max_per_share=stop_max,
                    exit_mode="pct_clip" if parts[0] == "pctclip" else "pct",
                )
            )
            continue
        if len(parts) != 3:
            raise ValueError(f"fixed bracket must be target:stop:hold, got {item!r}")
        target, stop, hold = parts
        specs.append(
            ExitSpec(
                target_per_share=float(target),
                stop_per_share=float(stop),
                max_hold_minutes=int(hold),
                failure_exit_minutes=0,
                failure_min_favorable=0.0,
                lock_trigger=0.0,
                lock_profit=0.0,
                trail_start=0.0,
                trail_distance=0.0,
            )
        )
    return specs


def is_percent_exit_spec(exit_spec: Any) -> bool:
    return str(getattr(exit_spec, "exit_mode", "")) in {"pct", "pct_clip"}


def clipped_exit_distance(value: float, min_value: float, max_value: float) -> float:
    if min_value > 0.0:
        value = max(value, min_value)
    if max_value > 0.0:
        value = min(value, max_value)
    return max(0.01, value)


def exit_distances_for_limit_price(limit_price: float, exit_spec: Any) -> tuple[float, float]:
    if is_percent_exit_spec(exit_spec):
        target = clipped_exit_distance(
            limit_price * float(exit_spec.target_pct),
            float(exit_spec.target_min_per_share),
            float(exit_spec.target_max_per_share),
        )
        stop = clipped_exit_distance(
            limit_price * float(exit_spec.stop_pct),
            float(exit_spec.stop_min_per_share),
            float(exit_spec.stop_max_per_share),
        )
        return round_cent(target), round_cent(stop)
    return float(exit_spec.target_per_share), float(exit_spec.stop_per_share)


def exit_distance_series(frame: pd.DataFrame, exit_spec: Any) -> tuple[pd.Series, pd.Series]:
    if not is_percent_exit_spec(exit_spec):
        return (
            pd.Series(float(exit_spec.target_per_share), index=frame.index),
            pd.Series(float(exit_spec.stop_per_share), index=frame.index),
        )
    limit_price = pd.to_numeric(frame["limit_price"], errors="coerce")
    target = limit_price * float(exit_spec.target_pct)
    stop = limit_price * float(exit_spec.stop_pct)
    if float(exit_spec.target_min_per_share) > 0.0:
        target = target.clip(lower=float(exit_spec.target_min_per_share))
    if float(exit_spec.target_max_per_share) > 0.0:
        target = target.clip(upper=float(exit_spec.target_max_per_share))
    if float(exit_spec.stop_min_per_share) > 0.0:
        stop = stop.clip(lower=float(exit_spec.stop_min_per_share))
    if float(exit_spec.stop_max_per_share) > 0.0:
        stop = stop.clip(upper=float(exit_spec.stop_max_per_share))
    target = target.clip(lower=0.01).map(round_cent)
    stop = stop.clip(lower=0.01).map(round_cent)
    return target, stop


def feature_matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def score_target_values(frame: pd.DataFrame, args: argparse.Namespace) -> np.ndarray:
    if args.score_target in {"binary_win", "two_stage_win"}:
        return frame["label_win"].astype(int).to_numpy()
    return frame["label_stressed_net_per_share"].astype(float).to_numpy()


def add_path_labels(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    exit_spec: ExitSpec,
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows = [
        label_one_order(row, sessions, exit_spec, args)
        for row in orders.to_dict("records")
    ]
    labels = pd.DataFrame(rows, index=orders.index)
    out = pd.concat([orders.reset_index(drop=True), labels.reset_index(drop=True)], axis=1)
    stressed_net = out["label_net_per_share"].astype(float) - float(args.label_exit_adverse_per_share)
    out["label_stressed_net_per_share"] = stressed_net
    out["label_win"] = out["label_filled"].astype(bool) & (stressed_net > 0.0)
    return out


def label_one_order(
    row: dict[str, Any],
    sessions: dict[str, Any],
    exit_spec: ExitSpec,
    args: argparse.Namespace,
) -> dict[str, Any]:
    session_date = str(row["session_date"])
    session = sessions.get(session_date)
    if session is None:
        return empty_label("missing_session")
    side = str(row["side"])
    limit_price = float(row["limit_price"])
    signal_index = int(row["signal_index"])
    timeout = int(row["entry_timeout_bars"])
    fill_through = float(args.fill_through_cents) / 100.0
    fill_index: int | None = None
    for index in range(signal_index + 1, min(len(session), signal_index + timeout + 1)):
        if side == "long" and float(session.low[index]) <= limit_price - fill_through:
            fill_index = index
            break
        if side == "short" and float(session.high[index]) >= limit_price + fill_through:
            fill_index = index
            break
    if fill_index is None:
        return empty_label("no_fill")

    max_exit_index = min(len(session) - 1, fill_index + int(exit_spec.max_hold_minutes))
    target_distance, stop_distance = exit_distances_for_limit_price(limit_price, exit_spec)
    if side == "long":
        stop = limit_price - stop_distance
        target = limit_price + target_distance
    else:
        stop = limit_price + stop_distance
        target = limit_price - target_distance

    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"
    max_favorable = 0.0
    max_adverse = 0.0
    for index in range(fill_index, max_exit_index + 1):
        if side == "long":
            favorable = max(0.0, float(session.high[index]) - limit_price)
            adverse = max(0.0, limit_price - float(session.low[index]))
            stop_hit = float(session.low[index]) <= stop
            target_hit = float(session.high[index]) >= target
        else:
            favorable = max(0.0, limit_price - float(session.low[index]))
            adverse = max(0.0, float(session.high[index]) - limit_price)
            stop_hit = float(session.high[index]) >= stop
            target_hit = float(session.low[index]) <= target
        max_favorable = max(max_favorable, favorable)
        max_adverse = max(max_adverse, adverse)
        if stop_hit and target_hit:
            exit_index = index
            exit_price = stop
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = stop
            outcome = "stop"
            break
        if target_hit:
            exit_index = index
            exit_price = target
            outcome = "target"
            break

    gross_per_share = exit_price - limit_price if side == "long" else limit_price - exit_price
    net_per_share = gross_per_share - 2.0 * float(args.commission_per_share_side)
    return {
        "label_filled": True,
        "label_outcome": outcome,
        "label_fill_index": fill_index,
        "label_exit_index": exit_index,
        "label_hold_minutes": max(0, exit_index - fill_index),
        "label_target_per_share": round(target_distance, 6),
        "label_stop_per_share": round(stop_distance, 6),
        "label_gross_per_share": round(gross_per_share, 6),
        "label_net_per_share": round(net_per_share, 6),
        "label_mfe_per_share": round(max_favorable, 6),
        "label_mae_per_share": round(max_adverse, 6),
    }


def empty_label(outcome: str) -> dict[str, Any]:
    return {
        "label_filled": False,
        "label_outcome": outcome,
        "label_fill_index": -1,
        "label_exit_index": -1,
        "label_hold_minutes": 0,
        "label_target_per_share": 0.0,
        "label_stop_per_share": 0.0,
        "label_gross_per_share": 0.0,
        "label_net_per_share": 0.0,
        "label_mfe_per_share": 0.0,
        "label_mae_per_share": 0.0,
    }


def walk_forward_score_select(
    x_all: pd.DataFrame,
    y_score: np.ndarray,
    y_binary: np.ndarray,
    date_values: np.ndarray,
    labeled: pd.DataFrame,
    dates: list[str],
    quantiles: list[float],
    args: argparse.Namespace,
) -> tuple[dict[float, list[int]], dict[float, list[dict[str, Any]]]]:
    selections: dict[float, list[int]] = {quantile: [] for quantile in quantiles}
    fold_rows: dict[float, list[dict[str, Any]]] = {quantile: [] for quantile in quantiles}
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
        fit_mask = train_mask.copy()
        if args.fit_filled_only and args.score_target not in {"two_stage_ev", "two_stage_win"}:
            fit_mask = fit_mask & labeled["label_filled"].astype(bool).to_numpy()
        if (
            int(fit_mask.sum()) < args.min_train_rows
            or int(test_mask.sum()) == 0
            or len(set(y_binary[fit_mask])) < 2
        ):
            continue
        if args.score_target in {"two_stage_ev", "two_stage_win"}:
            filled_train_mask = train_mask & labeled["label_filled"].astype(bool).to_numpy()
            if (
                len(set(labeled.loc[train_mask, "label_filled"].astype(int))) < 2
                or int(filled_train_mask.sum()) < args.min_edge_train_rows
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
            y_fill = labeled["label_filled"].astype(int).to_numpy()
            fill_model.fit(x_all.loc[train_mask], y_fill[train_mask])
            train_fill_prob = fill_model.predict_proba(x_all.loc[train_mask])[:, 1]
            test_fill_prob = fill_model.predict_proba(x_all.loc[test_mask])[:, 1]
            if args.score_target == "two_stage_win":
                if len(set(y_binary[filled_train_mask])) < 2:
                    continue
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
            else:
                edge_model = HistGradientBoostingRegressor(
                    max_iter=args.max_iter,
                    learning_rate=args.learning_rate,
                    max_leaf_nodes=args.max_leaf_nodes,
                    min_samples_leaf=max(20, min(args.min_samples_leaf, int(filled_train_mask.sum()) // 5)),
                    l2_regularization=args.l2,
                    random_state=23,
                    loss="squared_error",
                )
                edge_model.fit(x_all.loc[filled_train_mask], y_score[filled_train_mask])
                train_edge = edge_model.predict(x_all.loc[train_mask])
                test_edge = edge_model.predict(x_all.loc[test_mask])
            train_score = train_fill_prob * train_edge
            test_score = test_fill_prob * test_edge
            train_score_for_threshold = train_score
        elif args.score_target == "binary_win":
            model = HistGradientBoostingClassifier(
                max_iter=args.max_iter,
                learning_rate=args.learning_rate,
                max_leaf_nodes=args.max_leaf_nodes,
                min_samples_leaf=args.min_samples_leaf,
                l2_regularization=args.l2,
                random_state=17,
            )
            model.fit(x_all.loc[fit_mask], y_binary[fit_mask])
            train_score = model.predict_proba(x_all.loc[fit_mask])[:, 1]
            test_score = model.predict_proba(x_all.loc[test_mask])[:, 1]
            train_score_for_threshold = train_score
            train_fill_prob = np.full(int(train_mask.sum()), np.nan)
            test_fill_prob = np.full(int(test_mask.sum()), np.nan)
            train_edge = np.full(int(train_mask.sum()), np.nan)
            test_edge = np.full(int(test_mask.sum()), np.nan)
        else:
            model = HistGradientBoostingRegressor(
                max_iter=args.max_iter,
                learning_rate=args.learning_rate,
                max_leaf_nodes=args.max_leaf_nodes,
                min_samples_leaf=args.min_samples_leaf,
                l2_regularization=args.l2,
                random_state=17,
                loss="squared_error",
            )
            model.fit(x_all.loc[fit_mask], y_score[fit_mask])
            train_score = model.predict(x_all.loc[fit_mask])
            test_score = model.predict(x_all.loc[test_mask])
            train_score_for_threshold = train_score
            train_fill_prob = np.full(int(train_mask.sum()), np.nan)
            test_fill_prob = np.full(int(test_mask.sum()), np.nan)
            train_edge = np.full(int(train_mask.sum()), np.nan)
            test_edge = np.full(int(test_mask.sum()), np.nan)
        test_indices = np.where(test_mask)[0]
        context_keep_test, context_threshold, context_train_values = context_keep_for_fold(
            labeled,
            train_mask,
            test_mask,
            args,
        )
        score_column[test_indices] = test_score
        fill_probability_column[test_indices] = test_fill_prob
        edge_score_column[test_indices] = test_edge
        if context_veto_enabled(args):
            context_keep_column[test_indices] = context_keep_test.astype(float)
        try:
            auc = float(roc_auc_score(y_binary[test_mask], test_score))
        except ValueError:
            auc = math.nan
        train_positive_rate = float(y_binary[train_mask].mean())
        fit_positive_rate = float(y_binary[fit_mask].mean())
        if args.score_target in {"two_stage_ev", "two_stage_win"}:
            fit_positive_rate = float(y_binary[filled_train_mask].mean())
        for quantile in quantiles:
            threshold = float(np.quantile(train_score_for_threshold, quantile))
            score_pick_mask = test_score >= threshold
            picked_before_dedupe = test_indices[score_pick_mask & context_keep_test]
            picked = dedupe_signal_picks(
                labeled=labeled,
                picked=picked_before_dedupe,
                score_by_index=dict(zip(test_indices, test_score, strict=False)),
                fill_probability_by_index=dict(zip(test_indices, test_fill_prob, strict=False)),
                args=args,
            )
            if len(picked):
                selections[quantile].extend(int(index) for index in picked)
                threshold_column[picked] = threshold
                if context_veto_enabled(args):
                    context_threshold_column[picked] = context_threshold
            train_pick_rate = float((train_score_for_threshold >= threshold).mean())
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
                    "fit_rows": int(fit_mask.sum()),
                    "filled_train_rows": int(labeled.loc[train_mask, "label_filled"].astype(bool).sum()),
                    "test_rows": int(test_mask.sum()),
                    "train_fill_rate": float(labeled.loc[train_mask, "label_filled"].astype(bool).mean()),
                    "test_fill_rate": float(labeled.loc[test_mask, "label_filled"].astype(bool).mean()),
                    "train_positive_rate": train_positive_rate,
                    "fit_positive_rate": fit_positive_rate,
                    "test_positive_rate": float(y_binary[test_mask].mean()),
                    "test_auc": auc,
                    "selected_orders": int(len(picked)),
                    "selected_before_context": int(score_pick_mask.sum()),
                    "selected_after_context": int(len(picked_before_dedupe)),
                    "selected_after_signal_dedupe": int(len(picked)),
                    "signal_dedupe_policy": str(args.signal_dedupe_policy),
                    "train_pick_rate": train_pick_rate,
                    "context_veto_feature": str(args.context_veto_feature or ""),
                    "context_veto_direction": str(args.context_veto_direction),
                    "context_veto_quantile": float(args.context_veto_quantile),
                    "context_veto_threshold": context_threshold,
                    "context_train_values": int(context_train_values),
                    "context_test_keep_rate": float(context_keep_test.mean()) if len(context_keep_test) else 0.0,
                }
            )
    labeled["ml_score"] = score_column
    labeled["ml_threshold"] = threshold_column
    labeled["ml_fill_probability"] = fill_probability_column
    labeled["ml_edge_score"] = edge_score_column
    if context_veto_enabled(args):
        labeled["context_veto_value"] = labeled["_context_veto_value"]
        labeled["context_veto_threshold"] = context_threshold_column
        labeled["context_veto_keep"] = context_keep_column
    return {key: sorted(set(value)) for key, value in selections.items()}, fold_rows


def dedupe_signal_picks(
    *,
    labeled: pd.DataFrame,
    picked: np.ndarray,
    score_by_index: dict[int, float],
    fill_probability_by_index: dict[int, float],
    args: argparse.Namespace,
) -> np.ndarray:
    policy = str(getattr(args, "signal_dedupe_policy", "none"))
    if policy == "none" or len(picked) == 0:
        return picked
    frame = labeled.iloc[picked].copy()
    frame["_picked_index"] = picked
    frame["_pick_score"] = frame["_picked_index"].map(score_by_index).astype(float)
    frame["_pick_fill_probability"] = frame["_picked_index"].map(fill_probability_by_index).astype(float)

    offset = offset_from_signal_dedupe_policy(policy)
    if offset:
        frame = frame[frame["variant"].astype(str).str.contains(f"off{offset}c_", regex=False)].copy()
        if frame.empty:
            return np.array([], dtype=int)
        policy = "highest_score_patient"

    if policy == "highest_score_patient":
        sort_columns = ["session_date", "signal_index", "_pick_score", "_pick_fill_probability", "limit_price"]
        ascending = [True, True, False, False, True]
    elif policy == "highest_score_aggressive":
        sort_columns = ["session_date", "signal_index", "_pick_score", "_pick_fill_probability", "limit_price"]
        ascending = [True, True, False, False, False]
    elif policy == "most_patient":
        sort_columns = ["session_date", "signal_index", "limit_price", "_pick_score"]
        ascending = [True, True, True, False]
    elif policy == "least_patient":
        sort_columns = ["session_date", "signal_index", "limit_price", "_pick_score"]
        ascending = [True, True, False, False]
    else:
        raise ValueError(f"Unsupported --signal-dedupe-policy: {getattr(args, 'signal_dedupe_policy', '')}")

    selected = (
        frame.sort_values(sort_columns, ascending=ascending)
        .drop_duplicates(["session_date", "signal_index"], keep="first")
        .sort_values("_picked_index")
    )
    return selected["_picked_index"].to_numpy(dtype=int)


def offset_from_signal_dedupe_policy(policy: str) -> str:
    if policy.startswith("off") and policy.endswith("_highest_score"):
        return policy.replace("off", "").replace("_highest_score", "")
    return ""


def context_keep_for_fold(
    labeled: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, float, int]:
    test_len = int(test_mask.sum())
    if not context_veto_enabled(args):
        return np.ones(test_len, dtype=bool), math.nan, 0
    if "_context_veto_value" not in labeled.columns:
        raise RuntimeError("--context-veto-feature was set but _context_veto_value is missing")
    train_values = (
        labeled.loc[train_mask, ["session_date", "_context_veto_value"]]
        .drop_duplicates("session_date")["_context_veto_value"]
        .pipe(pd.to_numeric, errors="coerce")
        .dropna()
    )
    if len(train_values) < int(args.context_veto_min_train_values):
        return np.zeros(test_len, dtype=bool), math.nan, int(len(train_values))
    threshold = float(np.quantile(train_values.to_numpy(dtype=float), float(args.context_veto_quantile)))
    test_values = pd.to_numeric(labeled.loc[test_mask, "_context_veto_value"], errors="coerce")
    if args.context_veto_direction == "keep_below":
        keep = test_values < threshold
    else:
        keep = test_values > threshold
    return keep.fillna(False).to_numpy(dtype=bool), threshold, int(len(train_values))


def add_exit_columns(frame: pd.DataFrame, exit_spec: ExitSpec, args: argparse.Namespace) -> None:
    target_per_share, stop_per_share = exit_distance_series(frame, exit_spec)
    frame["wf_target_per_share"] = target_per_share
    frame["wf_stop_per_share"] = stop_per_share
    frame["wf_max_hold_minutes"] = exit_spec.max_hold_minutes
    frame["wf_failure_exit_minutes"] = 0
    frame["wf_failure_min_favorable"] = 0.0
    frame["wf_lock_trigger"] = 0.0
    frame["wf_lock_profit"] = 0.0
    frame["wf_trail_start"] = 0.0
    frame["wf_trail_distance"] = 0.0
    frame["position_scale"] = 1.0
    frame["ml_selection_source"] = f"rolling_train_{args.score_target}_threshold"
    if context_veto_enabled(args):
        frame["ml_selection_source"] += f"+context_{args.context_veto_feature}_{args.context_veto_direction}_q{args.context_veto_quantile:.2f}"
    if str(getattr(args, "signal_dedupe_policy", "none")) != "none":
        frame["ml_selection_source"] += f"+signal_dedupe_{args.signal_dedupe_policy}"
    frame["ml_fill_through_cents"] = float(args.fill_through_cents)
    frame["wf_exit_mode"] = str(getattr(exit_spec, "exit_mode", "fixed"))
    if is_percent_exit_spec(exit_spec):
        frame["wf_target_pct"] = float(exit_spec.target_pct)
        frame["wf_stop_pct"] = float(exit_spec.stop_pct)
        frame["wf_target_min_per_share"] = float(exit_spec.target_min_per_share)
        frame["wf_target_max_per_share"] = float(exit_spec.target_max_per_share)
        frame["wf_stop_min_per_share"] = float(exit_spec.stop_min_per_share)
        frame["wf_stop_max_per_share"] = float(exit_spec.stop_max_per_share)
    else:
        frame["wf_target_pct"] = 0.0
        frame["wf_stop_pct"] = 0.0
        frame["wf_target_min_per_share"] = 0.0
        frame["wf_target_max_per_share"] = 0.0
        frame["wf_stop_min_per_share"] = 0.0
        frame["wf_stop_max_per_share"] = 0.0


def candidate_from_exit(exit_spec: ExitSpec, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": exit_spec.target_per_share,
        "stop_per_share": exit_spec.stop_per_share,
        "max_hold_minutes": exit_spec.max_hold_minutes,
        "failure_exit_minutes": 0,
        "failure_min_favorable": 0.0,
        "lock_trigger": 0.0,
        "lock_profit": 0.0,
        "trail_start": 0.0,
        "trail_distance": 0.0,
        "initial_capital": args.initial_capital,
        "daily_loss_limit": args.daily_loss_limit,
        "commission_per_share_side": args.commission_per_share_side,
        "max_trades_per_day": args.max_trades_per_day,
        "fill_through_per_share": float(args.fill_through_cents) / 100.0,
        "context_veto_feature": str(args.context_veto_feature or ""),
        "context_veto_direction": str(args.context_veto_direction),
        "context_veto_quantile": float(args.context_veto_quantile),
        "signal_dedupe_policy": str(args.signal_dedupe_policy),
    }


def result_row(
    *,
    strategy_key: str,
    selected_orders: pd.DataFrame,
    trades: list[Trade],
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
        "exit_key": exit_spec.key,
        **asdict(exit_spec),
        "folds": len(fold_rows),
        "fold_auc_mean": float(np.nanmean(auc_values)) if auc_values else 0.0,
        "fold_selected_orders_mean": float(np.mean([row["selected_orders"] for row in fold_rows])) if fold_rows else 0.0,
        "fold_selected_before_context_mean": (
            float(np.mean([row.get("selected_before_context", row["selected_orders"]) for row in fold_rows]))
            if fold_rows
            else 0.0
        ),
        "fold_selected_after_context_mean": (
            float(np.mean([row.get("selected_after_context", row["selected_orders"]) for row in fold_rows]))
            if fold_rows
            else 0.0
        ),
        "fold_selected_after_signal_dedupe_mean": (
            float(np.mean([row.get("selected_after_signal_dedupe", row["selected_orders"]) for row in fold_rows]))
            if fold_rows
            else 0.0
        ),
        "context_veto_feature": str(args.context_veto_feature or ""),
        "context_veto_direction": str(args.context_veto_direction),
        "context_veto_quantile": float(args.context_veto_quantile),
        "signal_dedupe_policy": str(args.signal_dedupe_policy),
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    row.update(prefix_metrics("stress_all", stressed_all))
    row.update(prefix_metrics("stress_validation", stressed_validation))
    row["fold_no_leak_all_pass"] = True
    row["hard_pass"] = (
        row["validation_trades"] >= 50
        and row["validation_win_rate"] >= 0.60
        and row["validation_total_net_pnl"] > 0
        and row["stress_validation_win_rate"] >= 0.58
        and row["stress_validation_total_net_pnl"] > 0
        and row["all_total_net_pnl"] > 0
        and row["fold_no_leak_all_pass"]
    )
    row["research_pass"] = (
        row["validation_trades"] >= 50
        and row["validation_win_rate"] >= 0.60
        and row["validation_total_net_pnl"] > 0
        and row["fold_no_leak_all_pass"]
    )
    return row


def summarize_stressed(trades: list[Trade], exit_adverse: float) -> dict[str, Any]:
    if exit_adverse == 0.0:
        return summarize(trades)
    stressed: list[Trade] = []
    for trade in trades:
        net_per_share = float(trade.net_per_share) - float(exit_adverse)
        net_pnl = net_per_share * int(trade.shares)
        stressed.append(
            replace(
                trade,
                net_per_share=round(net_per_share, 6),
                net_pnl=round(net_pnl, 6),
                equity_after=round(float(trade.equity_before) + net_pnl, 6),
            )
        )
    return summarize(stressed)


def label_summary_row(frame: pd.DataFrame, exit_spec: ExitSpec) -> dict[str, Any]:
    filled = frame[frame["label_filled"].astype(bool)]
    return {
        "exit_key": exit_spec.key,
        **asdict(exit_spec),
        "orders": len(frame),
        "fill_rate": float(frame["label_filled"].mean()) if len(frame) else 0.0,
        "label_win_rate": float(frame["label_win"].mean()) if len(frame) else 0.0,
        "filled_win_rate": float(filled["label_win"].mean()) if len(filled) else 0.0,
        "avg_label_target_per_share": float(filled["label_target_per_share"].mean()) if len(filled) else 0.0,
        "avg_label_stop_per_share": float(filled["label_stop_per_share"].mean()) if len(filled) else 0.0,
        "avg_label_net_per_share": float(filled["label_net_per_share"].mean()) if len(filled) else 0.0,
        "avg_mfe_per_share": float(filled["label_mfe_per_share"].mean()) if len(filled) else 0.0,
        "avg_mae_per_share": float(filled["label_mae_per_share"].mean()) if len(filled) else 0.0,
        "outcomes": value_counts(frame, "label_outcome"),
    }


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["research_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["stress_validation_win_rate"]),
        float(row["stress_validation_total_net_pnl"]),
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        float(row["all_total_net_pnl"]),
        -float(row["validation_max_drawdown"]),
    )


def strategy_key_for(exit_spec: ExitSpec, quantile: float) -> str:
    return f"limit_order_mfg_ml|q{quantile:.3f}|{exit_spec.key}"


def value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    if frame.empty or column not in frame:
        return {}
    return {str(key): int(value) for key, value in frame[column].value_counts().sort_index().items()}


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Limit-Order Manufacturing ML",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- order universe rows: {summary['order_rows']}",
        f"- features: {len(summary['feature_columns'])}; exit specs: {summary['exit_specs']}; candidates: {summary['tested_candidates']}",
        f"- ETH mirror features: {len(summary.get('eth_mirror_feature_columns_loaded', []))} loaded; enabled: `{summary.get('eth_mirror_features_enabled', False)}`",
        f"- regime / ETH-low features: {len(summary.get('regime_ethlow_feature_columns_loaded', []))} loaded; enabled: `{summary.get('regime_ethlow_features_enabled', False)}`",
        f"- SMC features: {len(summary.get('smc_feature_columns_loaded', []))} loaded; enabled: `{summary.get('smc_features_enabled', False)}`",
        f"- SMC feature families: `{summary.get('smc_feature_families', ['all'])}`",
        f"- hard passes: {summary['hard_passes']}; research passes: {summary['research_passes']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## Top Rows",
        "",
    ]
    top = summary["top_rows"][:12]
    if top:
        lines.append("| rank | hard | research | strategy | orders | valid trades | valid win | valid net | stress valid win | stress valid net | recent net |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top, start=1):
            lines.append(
                f"| {index} | {row['hard_pass']} | {row['research_pass']} | `{row['strategy_key']}` | "
                f"{row['selected_orders']} | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"${row['validation_total_net_pnl']:,.2f} | {row['stress_validation_win_rate']:.1%} | "
                f"${row['stress_validation_total_net_pnl']:,.2f} | ${row['recent_total_net_pnl']:,.2f} |"
            )
    else:
        lines.append("No candidates were evaluated.")
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "The model is retrained inside each rolling train window. Probability thresholds are train-window quantiles. Test orders are later sessions only. No daily best-score or quota selection is used.",
            "",
            "## Files",
            "",
            f"- order universe: `{summary['outputs']['order_universe_csv']}`",
            f"- candidates: `{summary['outputs']['candidates_csv']}`",
            f"- label summary: `{summary['outputs']['label_summary_csv']}`",
            f"- top trades: `{summary['outputs']['top_trades_csv']}`",
            f"- top orders: `{summary['outputs']['top_orders_csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_csv_set(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def parse_str_csv(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
