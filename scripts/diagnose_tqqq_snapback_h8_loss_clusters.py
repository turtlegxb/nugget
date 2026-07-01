from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict
from datetime import date, datetime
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
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_limit_order_manufacturing_ml import (  # noqa: E402
    DEFAULT_QQQ_DATA,
    DEFAULT_UVXY_DATA,
    add_regime_ethlow_features,
    targeted_regime_feature_columns,
)
from walkforward_limit_path_selector import backtest_limit_path_candidate  # noqa: E402


DEFAULT_SOURCE_DIR = (
    ROOT_DIR / "data/research/tqqq_snapback_multiobjective_h8_q0905_scoreonly_20260629_v1"
)
DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snapback_h8_q0905_loss_cluster_diagnostic_20260629_v1"

CONTINUOUS_FEATURES = [
    "minute",
    "vwap_distance_pct",
    "ema_diff_pct",
    "volume_ratio",
    "session_move_pct",
    "prev_5_move_pct",
    "qqq_session_move_pct",
    "qqq_close_pos",
    "qqq_prev_5_move_pct",
    "qqq_ret_std_15",
    "uvxy_session_move_pct",
    "uvxy_close_pos",
    "uvxy_prev_5_move_pct",
    "uvxy_ret_std_15",
    "x_risk_on_session",
    "qqq_path_pre60_return_pct",
    "qqq_path_pre60_range_pct",
    "qqq_path_pre60_close_pos",
    "qqq_path_pre60_realized_vol",
    "tqqq_path_pre60_return_pct",
    "tqqq_path_pre60_range_pct",
    "tqqq_path_pre60_close_pos",
    "tqqq_path_pre60_realized_vol",
    "uvxy_path_pre60_return_pct",
    "uvxy_path_pre60_range_pct",
    "uvxy_path_pre60_close_pos",
    "uvxy_path_pre60_realized_vol",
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
    "ml_score",
    "ml_fill_probability",
    "ml_win_probability",
    "ml_stressed_ev",
    "ml_mfe",
    "ml_mae",
    "ml_mfe_mae_margin",
]

CATEGORICAL_FILTER_COLUMNS = [
    "signal_bucket_30",
    "signal_bucket_15",
    "weekday",
    "offset_cents",
    "timeout_bars",
    "move_bp",
    "wick_cents",
    "entry_timeout_bars",
]

BUCKET_COLUMNS = CATEGORICAL_FILTER_COLUMNS + [
    "outcome",
    "fill_latency_bucket",
    "hold_bucket",
    "month",
]


def diagnostic_continuous_features(frame: pd.DataFrame) -> list[str]:
    features: list[str] = []
    for column in CONTINUOUS_FEATURES + targeted_regime_feature_columns(frame):
        if column in features or column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.nunique(dropna=True) <= 1:
            continue
        features.append(column)
    return features


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diagnose q0.905 h8 snapback winners/losers and train-threshold filter hypotheses."
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--eth-qqq-data", type=Path, default=DEFAULT_QQQ_DATA)
    parser.add_argument("--eth-uvxy-data", type=Path, default=DEFAULT_UVXY_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--output-prefix", default="loss_cluster")
    parser.add_argument("--split-date", default="")
    parser.add_argument("--recent-start", default="")
    parser.add_argument("--stress-per-share", type=float, default=0.08)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--max-trades-per-day", type=int, default=9999)
    parser.add_argument("--target-per-share", type=float, default=0.70)
    parser.add_argument("--stop-per-share", type=float, default=0.40)
    parser.add_argument("--max-hold-minutes", type=int, default=8)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--quantiles", default="0.20,0.30,0.40,0.50,0.60,0.70,0.80")
    parser.add_argument(
        "--enable-regime-ethlow-features",
        action="store_true",
        help="Add compact market-regime and ETH low/reclaim features before diagnostics.",
    )
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.source_dir / "multiobjective_summary.json"
    source_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    split_date = args.split_date or str(source_summary.get("split_date") or "2025-10-27")
    recent_start = args.recent_start or str(source_summary.get("recent_start") or "2026-05-27")

    orders = pd.read_csv(args.source_dir / "multiobjective_top_orders.csv")
    if args.enable_regime_ethlow_features:
        existing_targeted = targeted_regime_feature_columns(orders)
        if existing_targeted:
            orders = orders.drop(columns=existing_targeted)
        orders = add_regime_ethlow_features(orders, args)
    trades = pd.read_csv(args.source_dir / "multiobjective_top_trades.csv")
    trade_features = merge_trade_features(trades, orders, split_date, recent_start, args.stress_per_share)
    diagnostic_features = diagnostic_continuous_features(trade_features)
    trade_features_path = args.out_dir / f"{args.output_prefix}_trade_features.csv"
    trade_features.to_csv(trade_features_path, index=False)

    bucket_metrics = build_bucket_metrics(trade_features, split_date, args.stress_per_share)
    bucket_metrics_path = args.out_dir / f"{args.output_prefix}_bucket_metrics.csv"
    bucket_metrics.to_csv(bucket_metrics_path, index=False)

    feature_contrast = build_feature_contrast(trade_features, split_date, diagnostic_features)
    feature_contrast_path = args.out_dir / f"{args.output_prefix}_feature_contrast.csv"
    feature_contrast.to_csv(feature_contrast_path, index=False)

    sessions = load_rth_sessions(args.data)
    candidate = build_candidate(args)
    filter_rows, top_filter_trades = scan_filters(
        orders=orders,
        sessions=sessions,
        split_date=split_date,
        recent_start=recent_start,
        stress_per_share=args.stress_per_share,
        min_validation_trades=int(args.min_validation_trades),
        candidate=candidate,
        quantiles=parse_float_csv(args.quantiles),
        feature_columns=diagnostic_continuous_features(orders),
    )
    filter_scan = pd.DataFrame(filter_rows).sort_values(
        ["train_rank_score", "validation_win_rate", "validation_total_net_pnl"],
        ascending=[False, False, False],
    )
    filter_scan_path = args.out_dir / f"{args.output_prefix}_filter_scan.csv"
    filter_scan.to_csv(filter_scan_path, index=False)

    top_filter_trades_path = args.out_dir / f"{args.output_prefix}_top_train_filter_trades.csv"
    if top_filter_trades is not None and len(top_filter_trades) > 0:
        pd.DataFrame([asdict(trade) for trade in top_filter_trades]).to_csv(top_filter_trades_path, index=False)

    report_path = args.out_dir / f"{args.output_prefix}_report.md"
    write_report(
        report_path=report_path,
        source_dir=args.source_dir,
        split_date=split_date,
        recent_start=recent_start,
        stress_per_share=args.stress_per_share,
        trade_features=trade_features,
        bucket_metrics=bucket_metrics,
        feature_contrast=feature_contrast,
        filter_scan=filter_scan,
        diagnostic_feature_count=len(diagnostic_features),
        paths={
            "trade_features": trade_features_path,
            "bucket_metrics": bucket_metrics_path,
            "feature_contrast": feature_contrast_path,
            "filter_scan": filter_scan_path,
            "top_filter_trades": top_filter_trades_path,
        },
    )

    summary = {
        "source_dir": str(args.source_dir),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start,
        "stress_per_share": args.stress_per_share,
        "regime_ethlow_features_enabled": bool(args.enable_regime_ethlow_features),
        "diagnostic_feature_count": len(diagnostic_features),
        "diagnostic_features": diagnostic_features,
        "baseline": period_summary(trade_features, split_date, recent_start, args.stress_per_share),
        "filter_rows": int(len(filter_scan)),
        "validation_basic_pass_filters": int(filter_scan.get("validation_basic_pass", pd.Series(dtype=bool)).sum()),
        "outputs": {
            "report": str(report_path),
            "trade_features": str(trade_features_path),
            "bucket_metrics": str(bucket_metrics_path),
            "feature_contrast": str(feature_contrast_path),
            "filter_scan": str(filter_scan_path),
            "top_filter_trades": str(top_filter_trades_path),
        },
    }
    (args.out_dir / f"{args.output_prefix}_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def merge_trade_features(
    trades: pd.DataFrame,
    orders: pd.DataFrame,
    split_date: str,
    recent_start: str,
    stress_per_share: float,
) -> pd.DataFrame:
    left = trades.reset_index(names="trade_row").copy()
    right = orders.reset_index(names="order_row").copy()
    left["entry_round"] = left["entry"].round(4)
    right["entry_round"] = right["limit_price"].round(4)
    merged = left.merge(
        right,
        left_on=["session_date", "entry_index", "exit_index", "entry_round", "outcome"],
        right_on=["session_date", "label_fill_index", "label_exit_index", "entry_round", "label_outcome"],
        how="left",
        suffixes=("_trade", "_order"),
    )
    merged["candidate_match_count"] = merged.groupby("trade_row")["order_row"].transform("count")
    merged = merged.sort_values(["trade_row", "order_row"]).groupby("trade_row", as_index=False).head(1).copy()

    merged["is_validation"] = merged["session_date"] >= split_date
    merged["is_recent"] = merged["session_date"] >= recent_start
    merged["is_win"] = merged["net_pnl"] > 0
    merged["stress_net_pnl"] = merged["net_pnl"] - merged["shares"] * stress_per_share
    merged["weekday"] = pd.to_datetime(merged["session_date"]).dt.day_name()
    merged["month"] = pd.to_datetime(merged["session_date"]).dt.to_period("M").astype(str)
    merged["signal_bucket_30"] = merged["minute"].apply(lambda value: minute_bucket(value, 30))
    merged["signal_bucket_15"] = merged["minute"].apply(lambda value: minute_bucket(value, 15))
    merged["fill_latency"] = merged["entry_index"] - merged["signal_index"]
    merged["fill_latency_bucket"] = merged["fill_latency"].apply(fill_latency_bucket)
    merged["hold_bucket"] = merged["hold_minutes"].apply(hold_bucket)
    variant_parts = merged["variant"].fillna("").apply(parse_variant)
    variant_frame = pd.DataFrame(list(variant_parts))
    for column in variant_frame.columns:
        merged[column] = variant_frame[column].values
    return merged


def parse_variant(value: str) -> dict[str, Any]:
    move = re.search(r"move(\d+)bp", value)
    wick = re.search(r"wick(\d+)c", value)
    off = re.search(r"off(\d+)c", value)
    timeout = re.search(r"_to(\d+)", value)
    return {
        "move_bp": int(move.group(1)) if move else np.nan,
        "wick_cents": int(wick.group(1)) if wick else np.nan,
        "offset_cents": int(off.group(1)) if off else np.nan,
        "timeout_bars": int(timeout.group(1)) if timeout else np.nan,
    }


def minute_bucket(value: Any, width: int) -> str:
    if pd.isna(value):
        return "missing"
    minute = int(value)
    start = (minute // width) * width
    end = start + width
    return f"{format_minute(start)}-{format_minute(end)}"


def format_minute(minute: int) -> str:
    hour = minute // 60
    rem = minute % 60
    return f"{hour:02d}:{rem:02d}"


def fill_latency_bucket(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    latency = int(value)
    if latency <= 1:
        return "1"
    if latency == 2:
        return "2"
    return "3+"


def hold_bucket(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    hold = int(value)
    if hold <= 2:
        return "0-2"
    if hold <= 5:
        return "3-5"
    return "6-8"


def build_bucket_metrics(frame: pd.DataFrame, split_date: str, stress_per_share: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for period_name, period_frame in [
        ("all", frame),
        ("train", frame[frame["session_date"] < split_date]),
        ("validation", frame[frame["session_date"] >= split_date]),
    ]:
        for column in BUCKET_COLUMNS:
            if column not in period_frame.columns:
                continue
            for value, group in period_frame.groupby(column, dropna=False):
                rows.append(
                    {
                        "period": period_name,
                        "feature": column,
                        "value": str(value),
                        **trade_frame_metrics(group, stress_per_share),
                    }
                )
    return pd.DataFrame(rows)


def build_feature_contrast(frame: pd.DataFrame, split_date: str, feature_columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for period_name, period_frame in [
        ("train", frame[frame["session_date"] < split_date]),
        ("validation", frame[frame["session_date"] >= split_date]),
    ]:
        for column in feature_columns + ["fill_latency", "hold_minutes"]:
            if column not in period_frame.columns:
                continue
            values = pd.to_numeric(period_frame[column], errors="coerce")
            if values.notna().sum() < 10:
                continue
            winners = period_frame[period_frame["is_win"]]
            losers = period_frame[~period_frame["is_win"]]
            win_values = pd.to_numeric(winners[column], errors="coerce")
            loss_values = pd.to_numeric(losers[column], errors="coerce")
            if win_values.notna().sum() < 3 or loss_values.notna().sum() < 3:
                continue
            rows.append(
                {
                    "period": period_name,
                    "feature": column,
                    "winner_mean": float(win_values.mean()),
                    "loser_mean": float(loss_values.mean()),
                    "mean_diff_win_minus_loss": float(win_values.mean() - loss_values.mean()),
                    "winner_median": float(win_values.median()),
                    "loser_median": float(loss_values.median()),
                    "median_diff_win_minus_loss": float(win_values.median() - loss_values.median()),
                    "winner_count": int(win_values.notna().sum()),
                    "loser_count": int(loss_values.notna().sum()),
                }
            )
    return pd.DataFrame(rows)


def scan_filters(
    *,
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    split_date: str,
    recent_start: str,
    stress_per_share: float,
    min_validation_trades: int,
    candidate: dict[str, Any],
    quantiles: list[float],
    feature_columns: list[str],
) -> tuple[list[dict[str, Any]], list[Any] | None]:
    prepared = orders.copy()
    variant_parts = prepared["variant"].fillna("").apply(parse_variant)
    prepared = pd.concat([prepared, pd.DataFrame(list(variant_parts), index=prepared.index)], axis=1)
    prepared["weekday"] = pd.to_datetime(prepared["session_date"]).dt.day_name()
    prepared["signal_bucket_30"] = prepared["minute"].apply(lambda value: minute_bucket(value, 30))
    prepared["signal_bucket_15"] = prepared["minute"].apply(lambda value: minute_bucket(value, 15))
    train_orders = prepared[prepared["session_date"] < split_date]

    specs = [{"filter_key": "baseline", "filter_type": "baseline", "causal": True}]
    for column in feature_columns:
        if column not in prepared.columns:
            continue
        train_values = pd.to_numeric(train_orders[column], errors="coerce").dropna()
        if train_values.nunique() < 5:
            continue
        for quantile in quantiles:
            threshold = float(train_values.quantile(quantile))
            specs.append(
                {
                    "filter_key": f"{column}_ge_train_q{quantile:.2f}",
                    "filter_type": "continuous_keep_ge",
                    "feature": column,
                    "direction": "keep_ge",
                    "threshold": threshold,
                    "quantile": quantile,
                    "causal": True,
                }
            )
            specs.append(
                {
                    "filter_key": f"{column}_le_train_q{quantile:.2f}",
                    "filter_type": "continuous_keep_le",
                    "feature": column,
                    "direction": "keep_le",
                    "threshold": threshold,
                    "quantile": quantile,
                    "causal": True,
                }
            )

    for column in CATEGORICAL_FILTER_COLUMNS:
        if column not in prepared.columns:
            continue
        counts = train_orders[column].value_counts(dropna=False)
        for raw_value, count in counts.items():
            if int(count) < 20:
                continue
            value_label = str(raw_value)
            specs.append(
                {
                    "filter_key": f"{column}_drop_{value_label}",
                    "filter_type": "categorical_drop",
                    "feature": column,
                    "direction": "drop_eq",
                    "value": raw_value,
                    "causal": True,
                }
            )

    base_trades = replay(prepared, sessions, candidate, "baseline")
    base_metrics = period_metrics(base_trades, split_date, recent_start, stress_per_share)
    base_train_win = base_metrics["train_win_rate"]
    base_train_net = base_metrics["train_total_net_pnl"]

    rows: list[dict[str, Any]] = []
    best_train_key: tuple[float, float, float] | None = None
    best_train_trades: list[Any] | None = None
    for index, spec in enumerate(specs):
        filtered = apply_filter(prepared, spec)
        trades = replay(filtered, sessions, candidate, spec["filter_key"])
        metrics = period_metrics(trades, split_date, recent_start, stress_per_share)
        row = {
            **spec,
            "selected_orders": int(len(filtered)),
            "selected_sessions": int(filtered["session_date"].nunique()) if len(filtered) else 0,
            **metrics,
        }
        row["train_win_improvement"] = safe_float(row["train_win_rate"] - base_train_win)
        row["train_net_improvement"] = safe_float(row["train_total_net_pnl"] - base_train_net)
        row["validation_basic_pass"] = bool(
            row["validation_trades"] >= min_validation_trades
            and row["validation_win_rate"] >= 0.60
            and row["validation_total_net_pnl"] > 0
            and row["validation_stress_total_net_pnl"] > 0
            and row["validation_worst_day"] >= -500.0
        )
        row["train_rank_score"] = train_rank_score(row, base_metrics)
        rows.append(row)
        rank_key = (
            float(row["train_rank_score"]),
            float(row["validation_win_rate"]),
            float(row["validation_total_net_pnl"]),
        )
        if index > 0 and row["validation_trades"] >= min_validation_trades:
            if best_train_key is None or rank_key > best_train_key:
                best_train_key = rank_key
                best_train_trades = trades
    return rows, best_train_trades


def apply_filter(frame: pd.DataFrame, spec: dict[str, Any]) -> pd.DataFrame:
    if spec["filter_type"] == "baseline":
        return frame.copy()
    column = str(spec["feature"])
    if spec["filter_type"] == "continuous_keep_ge":
        values = pd.to_numeric(frame[column], errors="coerce")
        return frame[values >= float(spec["threshold"])].copy()
    if spec["filter_type"] == "continuous_keep_le":
        values = pd.to_numeric(frame[column], errors="coerce")
        return frame[values <= float(spec["threshold"])].copy()
    if spec["filter_type"] == "categorical_drop":
        value = spec["value"]
        if pd.isna(value):
            return frame[frame[column].notna()].copy()
        return frame[frame[column] != value].copy()
    raise ValueError(f"Unknown filter type: {spec['filter_type']}")


def replay(frame: pd.DataFrame, sessions: dict[str, Any], candidate: dict[str, Any], strategy_key: str) -> list[Any]:
    if frame.empty:
        return []
    ordered = frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    return backtest_limit_path_candidate(group_orders(ordered), sessions, candidate, strategy_key=strategy_key)


def build_candidate(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": float(args.target_per_share),
        "stop_per_share": float(args.stop_per_share),
        "max_hold_minutes": int(args.max_hold_minutes),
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


def period_metrics(
    trades: list[Any],
    split_date: str,
    recent_start: str,
    stress_per_share: float,
) -> dict[str, Any]:
    frame = pd.DataFrame([asdict(trade) for trade in trades])
    if frame.empty:
        return flatten_period_metrics("all", frame, stress_per_share) | flatten_period_metrics(
            "train", frame, stress_per_share
        ) | flatten_period_metrics("validation", frame, stress_per_share) | flatten_period_metrics(
            "recent", frame, stress_per_share
        )
    train = frame[frame["session_date"] < split_date]
    validation = frame[frame["session_date"] >= split_date]
    recent = frame[frame["session_date"] >= recent_start]
    return (
        flatten_period_metrics("all", frame, stress_per_share)
        | flatten_period_metrics("train", train, stress_per_share)
        | flatten_period_metrics("validation", validation, stress_per_share)
        | flatten_period_metrics("recent", recent, stress_per_share)
    )


def flatten_period_metrics(prefix: str, frame: pd.DataFrame, stress_per_share: float) -> dict[str, Any]:
    metrics = trade_frame_metrics(frame, stress_per_share)
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def trade_frame_metrics(frame: pd.DataFrame, stress_per_share: float) -> dict[str, Any]:
    if frame.empty:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "total_net_pnl": 0.0,
            "stress_total_net_pnl": 0.0,
            "avg_net_pnl": 0.0,
            "avg_net_per_share": 0.0,
            "target_exits": 0,
            "stop_exits": 0,
            "time_exits": 0,
            "worst_day": 0.0,
            "positive_days": 0,
            "negative_days": 0,
            "avg_hold_minutes": 0.0,
        }
    stress_net = frame["net_pnl"] - frame["shares"] * stress_per_share
    daily = frame.groupby("session_date")["net_pnl"].sum()
    return {
        "trades": int(len(frame)),
        "win_rate": float((frame["net_pnl"] > 0).mean()),
        "total_net_pnl": float(frame["net_pnl"].sum()),
        "stress_total_net_pnl": float(stress_net.sum()),
        "avg_net_pnl": float(frame["net_pnl"].mean()),
        "avg_net_per_share": float(frame["net_per_share"].mean()),
        "target_exits": int((frame["outcome"] == "target").sum()),
        "stop_exits": int((frame["outcome"] == "stop").sum()),
        "time_exits": int((frame["outcome"] == "time_exit").sum()),
        "worst_day": float(daily.min()) if len(daily) else 0.0,
        "positive_days": int((daily > 0).sum()),
        "negative_days": int((daily < 0).sum()),
        "avg_hold_minutes": float(frame["hold_minutes"].mean()),
    }


def train_rank_score(row: dict[str, Any], base_metrics: dict[str, Any]) -> float:
    if row["train_trades"] < 20 or row["validation_trades"] < 50:
        return -1e9
    keep_ratio = row["train_trades"] / max(base_metrics["train_trades"], 1)
    if keep_ratio < 0.35:
        return -1e9
    return float(
        (row["train_win_rate"] - base_metrics["train_win_rate"]) * 100.0
        + (row["train_total_net_pnl"] - base_metrics["train_total_net_pnl"]) / 1000.0
        + (row["train_stress_total_net_pnl"] - base_metrics["train_stress_total_net_pnl"]) / 1500.0
        + min(keep_ratio, 1.0)
    )


def period_summary(
    frame: pd.DataFrame,
    split_date: str,
    recent_start: str,
    stress_per_share: float,
) -> dict[str, Any]:
    return {
        "all": trade_frame_metrics(frame, stress_per_share),
        "train": trade_frame_metrics(frame[frame["session_date"] < split_date], stress_per_share),
        "validation": trade_frame_metrics(frame[frame["session_date"] >= split_date], stress_per_share),
        "recent": trade_frame_metrics(frame[frame["session_date"] >= recent_start], stress_per_share),
    }


def write_report(
    *,
    report_path: Path,
    source_dir: Path,
    split_date: str,
    recent_start: str,
    stress_per_share: float,
    trade_features: pd.DataFrame,
    bucket_metrics: pd.DataFrame,
    feature_contrast: pd.DataFrame,
    filter_scan: pd.DataFrame,
    diagnostic_feature_count: int,
    paths: dict[str, Path],
) -> None:
    stress_label = stress_column_label(stress_per_share)
    baseline = period_summary(trade_features, split_date, recent_start, stress_per_share)
    validation_buckets = bucket_metrics[
        (bucket_metrics["period"] == "validation") & (bucket_metrics["trades"] >= 5)
    ].copy()
    loss_buckets = validation_buckets.sort_values(["win_rate", "total_net_pnl"]).head(15)
    train_ranked = filter_scan[filter_scan["filter_key"] != "baseline"].sort_values(
        ["train_rank_score", "validation_win_rate", "validation_total_net_pnl"],
        ascending=[False, False, False],
    )
    validation_pass = filter_scan[filter_scan["validation_basic_pass"]].sort_values(
        ["validation_win_rate", "validation_total_net_pnl"],
        ascending=[False, False],
    )
    validation_best = filter_scan[filter_scan["validation_trades"] >= 50].sort_values(
        ["validation_win_rate", "validation_total_net_pnl"],
        ascending=[False, False],
    )
    contrast_validation = feature_contrast[feature_contrast["period"] == "validation"].copy()
    contrast_validation["abs_median_diff"] = contrast_validation["median_diff_win_minus_loss"].abs()
    contrast_top = contrast_validation.sort_values("abs_median_diff", ascending=False).head(12)

    lines = [
        "# TQQQ Limit-Order Loss-Cluster Diagnostic",
        "",
        f"Source dir: `{source_dir}`",
        f"Split date: `{split_date}`",
        f"Recent start: `{recent_start}`",
        f"Stress label: `{stress_label}`",
        f"Continuous diagnostic features: `{diagnostic_feature_count}`",
        "",
        "## Baseline",
        "",
        metric_line("All", baseline["all"], stress_label),
        metric_line("Train", baseline["train"], stress_label),
        metric_line("Validation", baseline["validation"], stress_label),
        metric_line("Recent", baseline["recent"], stress_label),
        "",
        "## Validation Loss Buckets",
        "",
        markdown_table(
            loss_buckets,
            [
                "feature",
                "value",
                "trades",
                "win_rate",
                "total_net_pnl",
                "stress_total_net_pnl",
                "worst_day",
            ],
            limit=15,
        ),
        "",
        "## Validation Winner/Loser Feature Contrast",
        "",
        markdown_table(
            contrast_top,
            [
                "feature",
                "winner_median",
                "loser_median",
                "median_diff_win_minus_loss",
                "winner_mean",
                "loser_mean",
            ],
            limit=12,
        ),
        "",
        "## Train-Ranked Filter Hypotheses",
        "",
        "These are diagnostics only. Thresholds are derived from train selected orders, but choosing among many filters still requires a nested/walk-forward confirmation before promotion.",
        "",
        markdown_table(
            train_ranked,
            [
                "filter_key",
                "selected_orders",
                "train_trades",
                "train_win_rate",
                "train_total_net_pnl",
                "train_stress_total_net_pnl",
                "validation_trades",
                "validation_win_rate",
                "validation_total_net_pnl",
                "validation_stress_total_net_pnl",
                "validation_worst_day",
                "validation_basic_pass",
            ],
            limit=15,
        ),
        "",
        "## Validation-Best Diagnostics",
        "",
        markdown_table(
            validation_best,
            [
                "filter_key",
                "selected_orders",
                "validation_trades",
                "validation_win_rate",
                "validation_total_net_pnl",
                "validation_stress_total_net_pnl",
                "validation_worst_day",
                "train_trades",
                "train_win_rate",
                "train_total_net_pnl",
            ],
            limit=15,
        ),
        "",
        "## Validation Basic-Pass Filters",
        "",
        markdown_table(
            validation_pass,
            [
                "filter_key",
                "validation_trades",
                "validation_win_rate",
                "validation_total_net_pnl",
                "validation_stress_total_net_pnl",
                "validation_worst_day",
                "train_trades",
                "train_win_rate",
                "train_total_net_pnl",
            ],
            limit=20,
        )
        if len(validation_pass)
        else f"No scanned single filter satisfies validation trades >= 50, win >= 60%, net > 0, {stress_label} > 0, and worst day >= -500.",
        "",
        "## Outputs",
        "",
    ]
    for label, path in paths.items():
        lines.append(f"- {label}: `{path}`")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def stress_column_label(stress_per_share: float) -> str:
    cents = int(round(stress_per_share * 100))
    return f"stress{cents}"


def metric_line(label: str, metrics: dict[str, Any], stress_label: str) -> str:
    return (
        f"- {label}: trades `{metrics['trades']}`, win `{metrics['win_rate']:.2%}`, "
        f"net `${metrics['total_net_pnl']:,.2f}`, {stress_label} `${metrics['stress_total_net_pnl']:,.2f}`, "
        f"worst day `${metrics['worst_day']:,.2f}`"
    )


def markdown_table(frame: pd.DataFrame, columns: list[str], *, limit: int) -> str:
    if frame.empty:
        return "_No rows._"
    subset = frame.loc[:, [column for column in columns if column in frame.columns]].head(limit).copy()
    for column in subset.columns:
        if pd.api.types.is_float_dtype(subset[column]):
            if "rate" in column:
                subset[column] = subset[column].map(lambda value: f"{value:.2%}")
            else:
                subset[column] = subset[column].map(lambda value: f"{value:,.4f}")
    rendered = subset.fillna("").astype(str)
    header = "| " + " | ".join(rendered.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(rendered.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in rendered.to_numpy().tolist()]
    return "\n".join([header, separator, *rows])


def parse_float_csv(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def safe_float(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numeric):
        return 0.0
    return numeric


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if isinstance(value, tuple):
        return [to_native(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
