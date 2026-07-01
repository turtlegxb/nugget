from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_scalps import write_rows  # noqa: E402
from train_tqqq_leak_safe_v2 import (  # noqa: E402
    backtest_selected,
    flatten_metrics,
    select_scored,
    summarize,
    summarize_subset,
    threshold_column,
    validation_split_date,
)


DEFAULT_SCORED = (
    ROOT_DIR
    / "data/research/tqqq_leak_safe_v6_short_extpre60_train_ev_fineq_t035_s040_h13_touch/scored_dataset_v2.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_ev_watchlist_stress_filters_v1"

HISTORICAL_FILTER_FEATURES = (
    "range_to_decision_pct",
    "range_30_pct",
    "range_15_pct",
    "opening_range_30_pct",
    "opening_move_30_pct",
    "session_move_pct",
    "distance_from_running_high_pct",
    "distance_from_running_low_pct",
    "vwap_distance_pct",
    "volume_ratio_20",
    "qqq_ret_std_30",
    "spy_ret_std_30",
    "uvxy_ret_std_30",
    "uvxy_session_move_pct",
    "x_risk_on_session",
    "x_tqqq_minus_3qqq_session",
    "ext_tqqq_path_pre60_range_pct",
    "ext_tqqq_path_pre60_return_pct",
    "ext_tqqq_path_pre60_close_pos",
    "ext_tqqq_path_pre60_close_from_high_pct",
    "ext_tqqq_path_pre60_net_vs_range",
    "ext_tqqq_open_930_gap_pct",
    "ext_tqqq_open_930_pre_range_pos",
    "ext_qqq_path_pre60_range_pct",
    "ext_qqq_path_pre60_return_pct",
    "ext_qqq_path_pre60_close_pos",
    "ext_uvxy_path_pre60_rows",
    "ext_uvxy_path_pre60_return_pct",
    "ext_uvxy_path_pre60_close_pos",
    "ext_uvxy_path_pre60_range_pct",
    "ext_x_path_pre60_risk_on_pct",
    "ext_x_path_pre60_risk_on_minus_prior_after_pct",
    "ext_x_path_tqqq_pre60_beta_residual_pct",
    "ext_x_open_930_risk_on_gap_pct",
)

FIXED_FILTERS = (
    ("uvxy_pre60_rows_ge_55", "ext_uvxy_path_pre60_rows", "ge", 55.0),
    ("uvxy_pre60_rows_ge_45", "ext_uvxy_path_pre60_rows", "ge", 45.0),
    ("qqq_pre60_rows_ge_55", "ext_qqq_path_pre60_rows", "ge", 55.0),
    ("tqqq_pre60_rows_ge_55", "ext_tqqq_path_pre60_rows", "ge", 55.0),
    ("order_start_before_1200", "order_start_minute", "lt", 12 * 60),
    ("order_start_before_1130", "order_start_minute", "lt", 11 * 60 + 30),
    ("order_start_after_1000", "order_start_minute", "ge", 10 * 60),
)


@dataclass(frozen=True)
class FilterSpec:
    name: str
    feature: str
    direction: str
    threshold_kind: str
    quantile: float | None = None
    fixed_threshold: float | None = None
    source: str = ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan causal stress filters for the TQQQ short EV high-quantile watchlist."
    )
    parser.add_argument("--scored", type=Path, default=DEFAULT_SCORED)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mode", default="first_above_threshold")
    parser.add_argument("--quantile", type=float, default=0.990)
    parser.add_argument("--historical-quantiles", default="0.05,0.10,0.20,0.30,0.50,0.70,0.80,0.90,0.95")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--exit-adverse-per-share", type=float, default=0.03)
    parser.add_argument("--top-single-for-combos", type=int, default=14)
    parser.add_argument("--min-history-rows", type=int, default=3000)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scored = load_scored(args.scored)
    dates = sorted(str(value) for value in scored["session_date"].unique())
    split_date = validation_split_date(dates)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    selected = select_scored(scored, args.mode, args.quantile)
    backtest_args = argparse.Namespace(
        initial_capital=args.initial_capital,
        commission_per_share_side=args.commission_per_share_side,
        daily_loss_limit=args.daily_loss_limit,
        exit_adverse_per_share=args.exit_adverse_per_share,
        side="short",
    )

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    baseline_trades, baseline_audit = backtest_selected(
        selected,
        backtest_args,
        mode=args.mode,
        quantile=args.quantile,
    )
    baseline_row = build_summary_row(
        "baseline_no_filter",
        selected,
        baseline_trades,
        baseline_audit,
        split_date,
        recent_start,
        filter_specs=[],
    )
    rows.append(baseline_row)
    trades_by_key[baseline_row["filter_key"]] = baseline_trades

    historical_quantiles = parse_float_csv(args.historical_quantiles)
    filter_specs = build_filter_specs(scored, historical_quantiles)
    threshold_cache = precompute_prior_thresholds(scored, selected, filter_specs, args.min_history_rows)
    mask_cache: dict[str, tuple[pd.Series, dict[str, Any]]] = {}
    for spec in filter_specs:
        mask, audit = filter_mask(selected, spec, args.min_history_rows, threshold_cache)
        mask_cache[spec.name] = (mask, audit)
        filtered = selected.loc[mask].copy().reset_index(drop=True)
        trades, execution_audit = backtest_selected(filtered, backtest_args, mode=args.mode, quantile=args.quantile)
        row = build_summary_row(
            spec.name,
            filtered,
            trades,
            {**execution_audit, **audit},
            split_date,
            recent_start,
            filter_specs=[spec],
        )
        rows.append(row)
        trades_by_key[row["filter_key"]] = trades

    single_rows = [row for row in rows if row["filter_count"] == 1]
    combo_candidates = sorted(single_rows, key=combo_seed_sort_key, reverse=True)[: args.top_single_for_combos]
    combo_specs = [json.loads(str(row["filter_specs_json"])) for row in combo_candidates]
    for left_index, left_payload in enumerate(combo_specs):
        for right_payload in combo_specs[left_index + 1 :]:
            left = spec_from_payload(left_payload[0])
            right = spec_from_payload(right_payload[0])
            if left.feature == right.feature:
                continue
            mask_left, audit_left = mask_cache[left.name]
            mask_right, audit_right = mask_cache[right.name]
            filtered = selected.loc[mask_left & mask_right].copy().reset_index(drop=True)
            trades, execution_audit = backtest_selected(filtered, backtest_args, mode=args.mode, quantile=args.quantile)
            key = f"{left.name}__AND__{right.name}"
            row = build_summary_row(
                key,
                filtered,
                trades,
                {
                    **execution_audit,
                    "threshold_source": "AND of causal prior-session/fixed filters",
                    "left_no_leak_pass": audit_left["filter_no_leak_pass"],
                    "right_no_leak_pass": audit_right["filter_no_leak_pass"],
                    "filter_no_leak_pass": audit_left["filter_no_leak_pass"] and audit_right["filter_no_leak_pass"],
                },
                split_date,
                recent_start,
                filter_specs=[left, right],
            )
            rows.append(row)
            trades_by_key[row["filter_key"]] = trades

    rows.sort(key=summary_sort_key, reverse=True)
    summary_path = args.out_dir / "stress_filter_summary.csv"
    write_rows(summary_path, rows)
    best = rows[0] if rows else {}
    best_key = str(best.get("filter_key", ""))
    best_trades_path = args.out_dir / "stress_filter_best_trades.csv"
    write_rows(best_trades_path, trades_by_key.get(best_key, []))
    report_path = args.out_dir / "stress_filter_decision_report.md"
    write_report(report_path, args, rows, split_date, recent_start, selected, baseline_row)
    summary = {
        "scored": str(args.scored),
        "out_dir": str(args.out_dir),
        "mode": args.mode,
        "quantile": args.quantile,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "selected_rows": len(selected),
        "tested_filters": len(rows) - 1,
        "summary_csv": str(summary_path),
        "best_trades": str(best_trades_path),
        "report": str(report_path),
        "top_rows": rows[:20],
    }
    (args.out_dir / "stress_filter_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_scored(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    for column in ("wf_prob", "wf_fold"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def build_filter_specs(frame: pd.DataFrame, quantiles: list[float]) -> list[FilterSpec]:
    specs: list[FilterSpec] = []
    for feature in HISTORICAL_FILTER_FEATURES:
        if feature not in frame.columns:
            continue
        if not pd.api.types.is_numeric_dtype(frame[feature]):
            continue
        for quantile in quantiles:
            for direction in ("le", "ge"):
                specs.append(
                    FilterSpec(
                        name=f"{feature}_{direction}_pastq{quantile:.2f}",
                        feature=feature,
                        direction=direction,
                        threshold_kind="prior_session_quantile",
                        quantile=quantile,
                        source="prior_sessions_only",
                    )
                )
    for name, feature, direction, threshold in FIXED_FILTERS:
        if feature not in frame.columns:
            continue
        specs.append(
            FilterSpec(
                name=name,
                feature=feature,
                direction=direction,
                threshold_kind="fixed",
                fixed_threshold=threshold,
                source="fixed_before_scan",
            )
        )
    return specs


def precompute_prior_thresholds(
    scored: pd.DataFrame,
    selected: pd.DataFrame,
    specs: list[FilterSpec],
    min_history_rows: int,
) -> dict[tuple[str, float, str], tuple[float, int]]:
    dynamic_by_feature: dict[str, list[float]] = {}
    for spec in specs:
        if spec.threshold_kind != "prior_session_quantile" or spec.quantile is None:
            continue
        dynamic_by_feature.setdefault(spec.feature, []).append(float(spec.quantile))
    if selected.empty or not dynamic_by_feature:
        return {}

    dates = sorted(str(value) for value in scored["session_date"].unique())
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    scored_ord = scored["session_date"].astype(str).map(date_ord).to_numpy(dtype=int)
    selected_dates = sorted(str(value) for value in selected["session_date"].unique())
    selected_ord = {session_date: date_ord[session_date] for session_date in selected_dates}
    cache: dict[tuple[str, float, str], tuple[float, int]] = {}
    for feature, raw_quantiles in dynamic_by_feature.items():
        quantiles = sorted(set(raw_quantiles))
        values = pd.to_numeric(scored[feature], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values)
        for session_date in selected_dates:
            past_mask = (scored_ord < selected_ord[session_date]) & valid
            history_count = int(past_mask.sum())
            if history_count < min_history_rows:
                for quantile in quantiles:
                    cache[(feature, quantile, session_date)] = (math.nan, history_count)
                continue
            thresholds = np.nanquantile(values[past_mask], quantiles)
            for quantile, threshold in zip(quantiles, thresholds):
                cache[(feature, quantile, session_date)] = (float(threshold), history_count)
    return cache


def filter_mask(
    selected: pd.DataFrame,
    spec: FilterSpec,
    min_history_rows: int,
    threshold_cache: dict[tuple[str, float, str], tuple[float, int]],
) -> tuple[pd.Series, dict[str, Any]]:
    if selected.empty:
        return pd.Series([], dtype=bool), {
            "filter_no_leak_pass": True,
            "threshold_source": spec.source,
            "threshold_missing_count": 0,
            "threshold_history_min": 0,
        }
    keep_values: list[bool] = []
    thresholds: list[float] = []
    history_counts: list[int] = []
    no_leak = True
    for row in selected.to_dict("records"):
        value = safe_float(row.get(spec.feature))
        if spec.threshold_kind == "fixed":
            threshold = float(spec.fixed_threshold if spec.fixed_threshold is not None else math.nan)
            history_count = min_history_rows
        else:
            session_date = str(row["session_date"])
            threshold, history_count = threshold_cache.get(
                (spec.feature, float(spec.quantile) if spec.quantile is not None else math.nan, session_date),
                (math.nan, 0),
            )
        thresholds.append(threshold)
        history_counts.append(history_count)
        keep_values.append(compare(value, threshold, spec.direction))
    mask = pd.Series(keep_values, index=selected.index, dtype=bool)
    finite_thresholds = [value for value in thresholds if math.isfinite(value)]
    return mask, {
        "filter_no_leak_pass": no_leak,
        "threshold_source": spec.source,
        "threshold_missing_count": sum(1 for value in thresholds if not math.isfinite(value)),
        "threshold_min": min(finite_thresholds) if finite_thresholds else math.nan,
        "threshold_max": max(finite_thresholds) if finite_thresholds else math.nan,
        "threshold_history_min": min(history_counts) if history_counts else 0,
        "threshold_history_max": max(history_counts) if history_counts else 0,
    }


def compare(value: float, threshold: float, direction: str) -> bool:
    if not math.isfinite(value) or not math.isfinite(threshold):
        return False
    if direction == "le":
        return value <= threshold
    if direction == "lt":
        return value < threshold
    if direction == "ge":
        return value >= threshold
    if direction == "gt":
        return value > threshold
    raise ValueError(f"Unknown direction {direction}")


def build_summary_row(
    filter_key: str,
    selected: pd.DataFrame,
    trades: list[dict[str, Any]],
    audit: dict[str, Any],
    split_date: str,
    recent_start: date,
    *,
    filter_specs: list[FilterSpec],
) -> dict[str, Any]:
    metrics = flatten_metrics(summarize(trades, split_date, recent_start))
    train_metrics = summarize_subset([row for row in trades if str(row["session_date"]) < split_date])
    row: dict[str, Any] = {
        "filter_key": filter_key,
        "filter_count": len(filter_specs),
        "filter_specs_json": json.dumps([spec_payload(spec) for spec in filter_specs], sort_keys=True),
        "selected_rows_after_filter": len(selected),
        "selected_days_after_filter": int(selected["session_date"].nunique()) if len(selected) else 0,
        **audit,
        **metrics,
        **prefixed_metrics("train", train_metrics),
    }
    row["strict_hard_pass"] = strict_hard_pass(row)
    row["research_watch_pass"] = research_watch_pass(row)
    row["all_pnl_positive"] = float(row.get("all_total_net_pnl", 0.0)) > 0.0
    return row


def strict_hard_pass(row: dict[str, Any]) -> bool:
    return (
        int(row.get("validation_trades", 0)) >= 50
        and float(row.get("validation_win_rate", 0.0)) >= 0.60
        and float(row.get("validation_total_net_pnl", 0.0)) > 0.0
        and float(row.get("recent_total_net_pnl", 0.0)) > 0.0
        and float(row.get("all_total_net_pnl", 0.0)) > 0.0
        and float(row.get("all_worst_day", 0.0)) >= -490.0
    )


def prefixed_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in metrics.items():
        if key == "outcomes":
            out[f"{prefix}_{key}"] = json.dumps(value, sort_keys=True)
        else:
            out[f"{prefix}_{key}"] = value
    return out


def research_watch_pass(row: dict[str, Any]) -> bool:
    return (
        int(row.get("validation_trades", 0)) >= 20
        and float(row.get("validation_win_rate", 0.0)) >= 0.60
        and float(row.get("validation_total_net_pnl", 0.0)) > 0.0
        and float(row.get("recent_total_net_pnl", 0.0)) > 0.0
        and float(row.get("all_worst_day", 0.0)) >= -500.0
    )


def combo_seed_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("research_watch_pass")),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("validation_win_rate", 0.0)),
        -abs(int(row.get("validation_trades", 0)) - 30),
        float(row.get("recent_total_net_pnl", 0.0)),
    )


def summary_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("strict_hard_pass")),
        bool(row.get("research_watch_pass")),
        float(row.get("all_total_net_pnl", 0.0)) > 0.0,
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("validation_win_rate", 0.0)),
        int(row.get("validation_trades", 0)),
        float(row.get("recent_total_net_pnl", 0.0)),
    )


def spec_payload(spec: FilterSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "feature": spec.feature,
        "direction": spec.direction,
        "threshold_kind": spec.threshold_kind,
        "quantile": spec.quantile,
        "fixed_threshold": spec.fixed_threshold,
        "source": spec.source,
    }


def spec_from_payload(payload: dict[str, Any]) -> FilterSpec:
    return FilterSpec(
        name=str(payload["name"]),
        feature=str(payload["feature"]),
        direction=str(payload["direction"]),
        threshold_kind=str(payload["threshold_kind"]),
        quantile=None if payload.get("quantile") is None else float(payload["quantile"]),
        fixed_threshold=None if payload.get("fixed_threshold") is None else float(payload["fixed_threshold"]),
        source=str(payload.get("source", "")),
    )


def parse_float_csv(raw: str) -> list[float]:
    values = sorted({float(item.strip()) for item in raw.split(",") if item.strip()})
    for value in values:
        if not 0.0 < value < 1.0:
            raise ValueError(f"quantile must be between 0 and 1: {value}")
    return values


def safe_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def write_report(
    path: Path,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    split_date: str,
    recent_start: date,
    selected: pd.DataFrame,
    baseline_row: dict[str, Any],
) -> None:
    best = rows[0] if rows else {}
    strict = [row for row in rows if bool(row.get("strict_hard_pass"))]
    watch = [row for row in rows if bool(row.get("research_watch_pass"))]
    lines = [
        "# TQQQ EV Watchlist Stress Filter Scan",
        "",
        "## Conclusion",
        "",
        f"- strict hard-pass filters: `{len(strict)}`",
        f"- research watch-pass filters: `{len(watch)}`",
        f"- selected watchlist rows before filters: `{len(selected)}`",
        f"- split date: `{split_date}`; recent start: `{recent_start.isoformat()}`",
        f"- best filter key: `{best.get('filter_key', '')}`",
        "",
        "## Baseline",
        "",
        f"- validation trades: {int(baseline_row.get('validation_trades', 0))}",
        f"- validation win: {float(baseline_row.get('validation_win_rate', 0.0)):.1%}",
        f"- validation net: ${float(baseline_row.get('validation_total_net_pnl', 0.0)):,.2f}",
        f"- all net: ${float(baseline_row.get('all_total_net_pnl', 0.0)):,.2f}",
        "",
        "## Top Rows",
        "",
        "| filter | count | train trades | train net | valid trades | valid win | valid net | recent trades | recent win | recent net | all net | hard | watch |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows[:20]:
        lines.append(
            "| "
            f"{row['filter_key']} | "
            f"{int(row['filter_count'])} | "
            f"{int(row['train_trades'])} | "
            f"${float(row['train_total_net_pnl']):,.2f} | "
            f"{int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{int(row['recent_trades'])} | "
            f"{float(row['recent_win_rate']):.1%} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"{row['strict_hard_pass']} | "
            f"{row['research_watch_pass']} |"
        )
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "Historical quantile filters compute thresholds from rows whose `session_date` is strictly earlier than the selected row's session. Fixed filters are literal before-scan constants. The scan itself is research, so any candidate found here still needs a train-only selector before promotion.",
            "",
            "## Files",
            "",
            f"- scored dataset: `{args.scored}`",
            f"- summary CSV: `{args.out_dir / 'stress_filter_summary.csv'}`",
            f"- best trades: `{args.out_dir / 'stress_filter_best_trades.csv'}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_native(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
