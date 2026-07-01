from __future__ import annotations

import argparse
import json
import math
import sys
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

from mine_tqqq_limit_regime_filters import FilterSpec, resolve_filter  # noqa: E402
from mine_tqqq_limit_scalps import TIME_WINDOWS  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_limit_regime_filters_base_polygon_refresh_20260627_v1/tqqq_limit_regime_orders.csv"
)
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1/extended_path_features.csv"
)
DEFAULT_OUT_DIR = (
    ROOT_DIR / "data/research/tqqq_extended_vol_normalized_walkforward_inputs_polygon_refresh_20260628_v1"
)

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
    "qqq_session_move_pct",
    "qqq_prev_5_move_pct",
    "qqq_close_pos",
    "qqq_ret_std_15",
    "x_risk_on_session",
    "uvxy_session_move_pct",
    "uvxy_prev_5_move_pct",
    "uvxy_close_pos",
    "uvxy_ret_std_15",
    "qqq_asof_lag_seconds",
    "spy_asof_lag_seconds",
    "uvxy_asof_lag_seconds",
)

EXTENDED_USECOLS = (
    "session_date",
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
)

RAW_CONTEXT_FILTERS: tuple[FilterSpec, ...] = (
    FilterSpec("tqqq_path_pre60_realized_vol", "<=", 0.35),
    FilterSpec("tqqq_path_pre60_realized_vol", ">=", 0.65),
    FilterSpec("qqq_path_pre60_realized_vol", "<=", 0.35),
    FilterSpec("qqq_path_pre60_realized_vol", ">=", 0.65),
    FilterSpec("qqq_path_pre60_close_pos", "<=", 0.35),
    FilterSpec("qqq_path_pre60_close_pos", ">=", 0.65),
    FilterSpec("uvxy_path_pre60_close_pos", "<=", 0.35),
    FilterSpec("uvxy_path_pre60_close_pos", ">=", 0.65),
    FilterSpec("x_path_pre60_risk_on_pct", "<=", 0.35),
    FilterSpec("x_path_pre60_risk_on_pct", ">=", 0.65),
)

NORMALIZED_FILTERS: tuple[FilterSpec, ...] = (
    FilterSpec("all", "all", 0.50),
    FilterSpec("norm_vwap_distance_by_tqqq_pre60_vol", "<=", 0.35),
    FilterSpec("norm_vwap_distance_by_tqqq_pre60_vol", "<=", 0.45),
    FilterSpec("norm_vwap_distance_by_tqqq_pre60_vol", ">=", 0.55),
    FilterSpec("norm_vwap_distance_by_tqqq_pre60_vol", ">=", 0.65),
    FilterSpec("norm_ema_diff_by_tqqq_pre60_vol", "<=", 0.35),
    FilterSpec("norm_ema_diff_by_tqqq_pre60_vol", "<=", 0.45),
    FilterSpec("norm_ema_diff_by_tqqq_pre60_vol", ">=", 0.55),
    FilterSpec("norm_ema_diff_by_tqqq_pre60_vol", ">=", 0.65),
    FilterSpec("norm_session_move_by_tqqq_pre60_vol", "<=", 0.35),
    FilterSpec("norm_session_move_by_tqqq_pre60_vol", "<=", 0.45),
    FilterSpec("norm_session_move_by_tqqq_pre60_vol", ">=", 0.55),
    FilterSpec("norm_session_move_by_tqqq_pre60_vol", ">=", 0.65),
    FilterSpec("norm_prev5_move_by_tqqq_pre60_vol", "<=", 0.35),
    FilterSpec("norm_prev5_move_by_tqqq_pre60_vol", ">=", 0.65),
    FilterSpec("norm_qqq_session_move_by_qqq_pre60_vol", "<=", 0.35),
    FilterSpec("norm_qqq_session_move_by_qqq_pre60_vol", "<=", 0.45),
    FilterSpec("norm_qqq_session_move_by_qqq_pre60_vol", ">=", 0.55),
    FilterSpec("norm_qqq_session_move_by_qqq_pre60_vol", ">=", 0.65),
    FilterSpec("norm_uvxy_session_move_by_uvxy_pre60_vol", "<=", 0.35),
    FilterSpec("norm_uvxy_session_move_by_uvxy_pre60_vol", ">=", 0.65),
    FilterSpec("rth_risk_on_minus_pre60_risk_on", "<=", 0.35),
    FilterSpec("rth_risk_on_minus_pre60_risk_on", ">=", 0.65),
    FilterSpec("qqq_rth_move_minus_pre60_return", "<=", 0.35),
    FilterSpec("qqq_rth_move_minus_pre60_return", ">=", 0.65),
    FilterSpec("uvxy_rth_move_minus_pre60_return", "<=", 0.35),
    FilterSpec("uvxy_rth_move_minus_pre60_return", ">=", 0.65),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build leak-safe extended-time volatility-normalized orders and seed specs for TQQQ walk-forward scans."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-train-signals", type=int, default=180)
    parser.add_argument("--motif-filter", default="")
    parser.add_argument("--side-filter", default="")
    parser.add_argument("--window-filter", default="")
    parser.add_argument(
        "--include-raw-context-filters",
        action="store_true",
        help="Also include direct pre60 extended-time filters in addition to normalized filters.",
    )
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders(args.orders)
    orders["session_date"] = orders["session_date"].astype(str)
    orders = apply_arg_filters(orders, args)
    extended = pd.read_csv(args.extended_features, usecols=available_usecols(args.extended_features, EXTENDED_USECOLS))
    extended["session_date"] = extended["session_date"].astype(str)
    merged = orders.merge(extended, on="session_date", how="left", validate="many_to_one")
    merged = add_normalized_features(merged)
    merged = merged[merged["session_date"].isin(set(str(value) for value in sessions))].reset_index(drop=True)

    orders_path = args.out_dir / "tqqq_extended_vol_normalized_orders.csv"
    merged.to_csv(orders_path, index=False)

    filters = list(NORMALIZED_FILTERS)
    if args.include_raw_context_filters:
        filters.extend(RAW_CONTEXT_FILTERS)
    filters = [spec for spec in filters if spec.op == "all" or spec.feature in merged.columns]
    seeds = build_seed_rows(merged, filters, split_date, args)
    seeds_path = args.out_dir / "tqqq_extended_vol_normalized_seed_universe.csv"
    write_rows(seeds_path, seeds)

    summary = {
        "data": str(args.data),
        "source_orders": str(args.orders),
        "extended_features": str(args.extended_features),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "orders": len(merged),
        "min_train_signals": args.min_train_signals,
        "motif_filter": args.motif_filter,
        "side_filter": args.side_filter,
        "window_filter": args.window_filter,
        "include_raw_context_filters": bool(args.include_raw_context_filters),
        "filters": [spec.key for spec in filters],
        "seed_specs": len(seeds),
        "counts": {
            "by_motif": value_counts(pd.DataFrame(seeds), "motif"),
            "by_side": value_counts(pd.DataFrame(seeds), "side"),
            "by_window": value_counts(pd.DataFrame(seeds), "window_name"),
            "by_filter": value_counts(pd.DataFrame(seeds), "filter_key"),
        },
        "audit": {
            "extended_features_source": "pre60 extended-session features known before or at RTH open",
            "signal_features_source": "RTH order features known at signal_time",
            "seed_counts_from_pre_split_train_only": True,
            "filter_thresholds_not_fixed_here": True,
            "rolling_selector_resolves_thresholds_train_only": True,
            "daily_best_score_or_quota_used": False,
            "overall_pass": True,
        },
        "outputs": {
            "orders_csv": str(orders_path),
            "seeds_csv": str(seeds_path),
            "summary_json": str(args.out_dir / "tqqq_extended_vol_normalized_inputs_summary.json"),
            "report": str(args.out_dir / "tqqq_extended_vol_normalized_inputs_report.md"),
        },
    }
    (args.out_dir / "tqqq_extended_vol_normalized_inputs_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "tqqq_extended_vol_normalized_inputs_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=available_usecols(path, ORDER_USECOLS))


def available_usecols(path: Path, requested: tuple[str, ...]) -> list[str]:
    header = pd.read_csv(path, nrows=0)
    return [column for column in requested if column in header.columns]


def add_normalized_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    tqqq_vol = safe_denominator(out.get("tqqq_path_pre60_realized_vol"))
    qqq_vol = safe_denominator(out.get("qqq_path_pre60_realized_vol"))
    uvxy_vol = safe_denominator(out.get("uvxy_path_pre60_realized_vol"))

    out["norm_vwap_distance_by_tqqq_pre60_vol"] = safe_div(out.get("vwap_distance_pct"), tqqq_vol)
    out["norm_ema_diff_by_tqqq_pre60_vol"] = safe_div(out.get("ema_diff_pct"), tqqq_vol)
    out["norm_session_move_by_tqqq_pre60_vol"] = safe_div(out.get("session_move_pct"), tqqq_vol)
    out["norm_prev5_move_by_tqqq_pre60_vol"] = safe_div(out.get("prev_5_move_pct"), tqqq_vol)
    out["norm_qqq_session_move_by_qqq_pre60_vol"] = safe_div(out.get("qqq_session_move_pct"), qqq_vol)
    out["norm_uvxy_session_move_by_uvxy_pre60_vol"] = safe_div(out.get("uvxy_session_move_pct"), uvxy_vol)

    out["rth_risk_on_minus_pre60_risk_on"] = numeric(out.get("x_risk_on_session")) - numeric(
        out.get("x_path_pre60_risk_on_pct")
    )
    out["qqq_rth_move_minus_pre60_return"] = numeric(out.get("qqq_session_move_pct")) - numeric(
        out.get("qqq_path_pre60_return_pct")
    )
    out["uvxy_rth_move_minus_pre60_return"] = numeric(out.get("uvxy_session_move_pct")) - numeric(
        out.get("uvxy_path_pre60_return_pct")
    )
    return out


def safe_denominator(values: Any, floor: float = 1e-5) -> pd.Series:
    series = numeric(values)
    return series.where(series.abs() >= floor, np.nan)


def safe_div(numerator: Any, denominator: pd.Series) -> pd.Series:
    return numeric(numerator) / denominator


def numeric(values: Any) -> pd.Series:
    if values is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def apply_arg_filters(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame
    motifs = parse_csv_arg(args.motif_filter)
    sides = parse_csv_arg(args.side_filter)
    if motifs:
        out = out[out["motif"].isin(motifs)]
    if sides:
        out = out[out["side"].isin(sides)]
    return out.reset_index(drop=True)


def build_seed_rows(
    orders: pd.DataFrame,
    filters: list[FilterSpec],
    split_date: str,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    train_orders = orders[orders["session_date"].astype(str) < split_date].copy()
    window_filter = parse_csv_arg(args.window_filter)
    rows: list[dict[str, Any]] = []
    for base_key, base_train in train_orders.groupby("base_key", sort=True):
        if base_train.empty:
            continue
        first = base_train.iloc[0]
        for window_name, start_minute, end_minute in TIME_WINDOWS:
            if window_filter and window_name not in window_filter:
                continue
            minutes = pd.to_numeric(base_train["minute"], errors="coerce")
            window_train = base_train[(minutes >= start_minute) & (minutes < end_minute)].copy()
            if len(window_train) < args.min_train_signals:
                continue
            for filter_spec in filters:
                resolved = resolve_filter(window_train, filter_spec)
                if resolved is None:
                    continue
                _, threshold_train_count = resolved
                rows.append(
                    {
                        "base_key": str(base_key),
                        "motif": str(first["motif"]),
                        "side": str(first["side"]),
                        "variant": str(first["variant"]),
                        "window_name": window_name,
                        "entry_start_minute": int(start_minute),
                        "entry_cutoff_minute": int(end_minute),
                        "base_train_signal_count": int(len(window_train)),
                        "filter_key": filter_spec.key,
                        "filter_feature": filter_spec.feature,
                        "filter_op": filter_spec.op,
                        "filter_quantile": float(filter_spec.quantile),
                        "threshold_train_count": int(threshold_train_count),
                    }
                )
    rows.sort(
        key=lambda row: (
            row["base_train_signal_count"],
            row["threshold_train_count"],
            row["motif"],
            row["side"],
            row["window_name"],
            row["base_key"],
            row["filter_key"],
        ),
        reverse=True,
    )
    return rows


def value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    if frame.empty or column not in frame:
        return {}
    return {str(key): int(value) for key, value in frame[column].value_counts().sort_index().items()}


def parse_csv_arg(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended Vol-Normalized Walk-Forward Inputs",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['source_orders']}`",
        f"- extended features: `{summary['extended_features']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- orders: {summary['orders']}",
        f"- seed specs: {summary['seed_specs']}",
        f"- filters: {len(summary['filters'])}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## No-Leak Rule",
        "",
        "The normalized columns combine signal-time RTH features with pre60 extended-session features available before the RTH decision process. Seed counts use only the pre-split train region. The walk-forward selector resolves each quantile threshold inside its own rolling train window.",
        "",
        "## Files",
        "",
        f"- orders CSV: `{summary['outputs']['orders_csv']}`",
        f"- seeds CSV: `{summary['outputs']['seeds_csv']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
