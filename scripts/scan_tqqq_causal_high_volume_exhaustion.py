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
from scan_tqqq_ev_watchlist_stress_filters import (  # noqa: E402
    FilterSpec,
    compare,
    precompute_prior_thresholds,
    spec_payload,
)
from train_tqqq_leak_safe_v2 import (  # noqa: E402
    backtest_selected,
    flatten_metrics,
    summarize,
    summarize_subset,
    threshold_column,
    validation_split_date,
)


DEFAULT_DATASET = (
    ROOT_DIR / "data/research/tqqq_leak_safe_v6_short_extpre60_t035_s040_h13_touch/tqqq_leak_safe_dataset_v2.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_causal_high_volume_exhaustion_v1"

CORE_VOLUME_QUANTILES = (0.70, 0.80, 0.90)
CONTEXT_SPECS = (
    ("distance_from_running_high_pct", "ge", 0.20),
    ("distance_from_running_high_pct", "ge", 0.50),
    ("distance_from_running_low_pct", "le", 0.70),
    ("range_to_decision_pct", "ge", 0.50),
    ("range_to_decision_pct", "ge", 0.70),
    ("range_30_pct", "ge", 0.70),
    ("vwap_distance_pct", "le", 0.80),
    ("vwap_distance_pct", "ge", 0.70),
    ("ext_tqqq_open_930_gap_pct", "ge", 0.20),
    ("ext_tqqq_open_930_pre_range_pos", "le", 0.30),
    ("ext_tqqq_path_pre60_close_from_high_pct", "le", 0.70),
    ("ext_tqqq_path_pre60_close_pos", "le", 0.70),
    ("ext_tqqq_path_pre60_close_pos", "le", 0.30),
    ("ext_tqqq_path_pre60_net_vs_range", "le", 0.90),
    ("ext_uvxy_path_pre60_rows", "le", 0.30),
    ("ext_uvxy_path_pre60_rows", "le", 0.50),
    ("ext_uvxy_path_pre60_range_pct", "le", 0.90),
    ("ext_x_path_pre60_risk_on_minus_prior_after_pct", "ge", 0.05),
    ("ext_x_open_930_risk_on_gap_pct", "ge", 0.10),
)
FIXED_SPECS = (
    FilterSpec(
        name="order_start_before_1200",
        feature="order_start_minute",
        direction="lt",
        threshold_kind="fixed",
        fixed_threshold=12 * 60,
        source="fixed_before_scan",
    ),
    FilterSpec(
        name="order_start_before_1130",
        feature="order_start_minute",
        direction="lt",
        threshold_kind="fixed",
        fixed_threshold=11 * 60 + 30,
        source="fixed_before_scan",
    ),
)


@dataclass(frozen=True)
class Rule:
    key: str
    specs: tuple[FilterSpec, ...]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan causal non-ML high-volume TQQQ short exhaustion rules.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--exit-adverse-per-share", type=float, default=0.03)
    parser.add_argument("--min-history-rows", type=int, default=3000)
    parser.add_argument("--max-context-pairs", type=int, default=28)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = load_dataset(args.dataset)
    dates = sorted(str(value) for value in frame["session_date"].unique())
    split_date = validation_split_date(dates)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    rules = build_rules(frame, args.max_context_pairs)
    all_specs = sorted({spec for rule in rules for spec in rule.specs}, key=lambda spec: spec.name)
    threshold_cache = precompute_prior_thresholds(frame, frame, list(all_specs), args.min_history_rows)

    backtest_args = argparse.Namespace(
        initial_capital=args.initial_capital,
        commission_per_share_side=args.commission_per_share_side,
        daily_loss_limit=args.daily_loss_limit,
        exit_adverse_per_share=args.exit_adverse_per_share,
        side="short",
    )
    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    for rule in rules:
        eligible = apply_rule(frame, rule, threshold_cache, args.min_history_rows)
        selected = (
            eligible.sort_values(["session_date", "decision_index"])
            .groupby("session_date", sort=False)
            .head(1)
            .copy()
            .reset_index(drop=True)
        )
        selected["wf_fold"] = 0
        selected["wf_prob"] = 1.0
        selected[threshold_column(0.5)] = 0.0
        trades, execution_audit = backtest_selected(
            selected,
            backtest_args,
            mode="first_above_threshold",
            quantile=0.5,
        )
        for trade in trades:
            trade["rule_key"] = rule.key
            trade["strategy_key"] = f"causal_high_volume_exhaustion|{rule.key}"
        row = build_summary_row(rule, selected, trades, execution_audit, split_date, recent_start)
        rows.append(row)
        trades_by_key[rule.key] = trades

    rows.sort(key=summary_sort_key, reverse=True)
    summary_path = args.out_dir / "high_volume_exhaustion_summary.csv"
    write_rows(summary_path, rows)
    best_key = str(rows[0]["rule_key"]) if rows else ""
    best_trades_path = args.out_dir / "high_volume_exhaustion_best_trades.csv"
    write_rows(best_trades_path, trades_by_key.get(best_key, []))
    report_path = args.out_dir / "high_volume_exhaustion_decision_report.md"
    write_report(report_path, args, rows, split_date, recent_start)
    summary = {
        "dataset": str(args.dataset),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "rules": len(rules),
        "summary_csv": str(summary_path),
        "best_trades": str(best_trades_path),
        "report": str(report_path),
        "top_rows": rows[:20],
    }
    (args.out_dir / "high_volume_exhaustion_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame = frame[frame["side"].astype(str).eq("short")].copy()
    return frame.sort_values(["session_date", "decision_index"]).reset_index(drop=True)


def build_rules(frame: pd.DataFrame, max_context_pairs: int) -> list[Rule]:
    rules: list[Rule] = []
    volume_specs = [
        spec("volume_ratio_20", "ge", quantile)
        for quantile in CORE_VOLUME_QUANTILES
        if "volume_ratio_20" in frame.columns
    ]
    context_specs = [
        spec(feature, direction, quantile)
        for feature, direction, quantile in CONTEXT_SPECS
        if feature in frame.columns and pd.api.types.is_numeric_dtype(frame[feature])
    ]
    fixed_specs = [item for item in FIXED_SPECS if item.feature in frame.columns]
    context_plus_fixed = context_specs + fixed_specs
    for volume in volume_specs:
        rules.append(rule_from_specs((volume,)))
        for context in context_plus_fixed:
            rules.append(rule_from_specs((volume, context)))
        pairs_added = 0
        for left_index, left in enumerate(context_plus_fixed):
            for right in context_plus_fixed[left_index + 1 :]:
                if left.feature == right.feature:
                    continue
                rules.append(rule_from_specs((volume, left, right)))
                pairs_added += 1
                if pairs_added >= max_context_pairs:
                    break
            if pairs_added >= max_context_pairs:
                break
    unique: dict[str, Rule] = {}
    for item in rules:
        unique[item.key] = item
    return list(unique.values())


def spec(feature: str, direction: str, quantile: float) -> FilterSpec:
    return FilterSpec(
        name=f"{feature}_{direction}_pastq{quantile:.2f}",
        feature=feature,
        direction=direction,
        threshold_kind="prior_session_quantile",
        quantile=quantile,
        source="prior_sessions_only",
    )


def rule_from_specs(specs: tuple[FilterSpec, ...]) -> Rule:
    ordered = tuple(sorted(specs, key=lambda item: item.name))
    return Rule(key="__AND__".join(item.name for item in ordered), specs=ordered)


def apply_rule(
    frame: pd.DataFrame,
    rule: Rule,
    threshold_cache: dict[tuple[str, float, str], tuple[float, int]],
    min_history_rows: int,
) -> pd.DataFrame:
    keep = np.ones(len(frame), dtype=bool)
    for item in rule.specs:
        keep &= spec_mask(frame, item, threshold_cache, min_history_rows)
    return frame.loc[keep].copy()


def spec_mask(
    frame: pd.DataFrame,
    item: FilterSpec,
    threshold_cache: dict[tuple[str, float, str], tuple[float, int]],
    min_history_rows: int,
) -> np.ndarray:
    values = pd.to_numeric(frame[item.feature], errors="coerce").to_numpy(dtype=float)
    if item.threshold_kind == "fixed":
        threshold = float(item.fixed_threshold if item.fixed_threshold is not None else math.nan)
        return np.array([compare(value, threshold, item.direction) for value in values], dtype=bool)
    out = np.zeros(len(frame), dtype=bool)
    quantile = float(item.quantile if item.quantile is not None else math.nan)
    dates = frame["session_date"].astype(str).to_numpy()
    for session_date in sorted(set(dates)):
        threshold, history_count = threshold_cache.get((item.feature, quantile, str(session_date)), (math.nan, 0))
        if history_count < min_history_rows or not math.isfinite(threshold):
            continue
        mask = dates == session_date
        out[mask] = [compare(value, threshold, item.direction) for value in values[mask]]
    return out


def build_summary_row(
    rule: Rule,
    selected: pd.DataFrame,
    trades: list[dict[str, Any]],
    audit: dict[str, Any],
    split_date: str,
    recent_start: date,
) -> dict[str, Any]:
    metrics = flatten_metrics(summarize(trades, split_date, recent_start))
    train_metrics = summarize_subset([row for row in trades if str(row["session_date"]) < split_date])
    row: dict[str, Any] = {
        "rule_key": rule.key,
        "spec_count": len(rule.specs),
        "specs_json": json.dumps([spec_payload(item) for item in rule.specs], sort_keys=True),
        "selected_rows": len(selected),
        "selected_days": int(selected["session_date"].nunique()) if len(selected) else 0,
        **audit,
        **metrics,
        **prefixed_metrics("train", train_metrics),
    }
    row["strict_hard_pass"] = strict_hard_pass(row)
    row["research_watch_pass"] = research_watch_pass(row)
    return row


def prefixed_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in metrics.items():
        if key == "outcomes":
            out[f"{prefix}_{key}"] = json.dumps(value, sort_keys=True)
        else:
            out[f"{prefix}_{key}"] = value
    return out


def strict_hard_pass(row: dict[str, Any]) -> bool:
    return (
        int(row.get("validation_trades", 0)) >= 50
        and float(row.get("validation_win_rate", 0.0)) >= 0.60
        and float(row.get("validation_total_net_pnl", 0.0)) > 0.0
        and int(row.get("train_trades", 0)) >= 20
        and float(row.get("train_total_net_pnl", 0.0)) > 0.0
        and float(row.get("recent_total_net_pnl", 0.0)) > 0.0
        and float(row.get("all_total_net_pnl", 0.0)) > 0.0
        and float(row.get("all_worst_day", 0.0)) >= -490.0
    )


def research_watch_pass(row: dict[str, Any]) -> bool:
    return (
        int(row.get("validation_trades", 0)) >= 20
        and float(row.get("validation_win_rate", 0.0)) >= 0.60
        and float(row.get("validation_total_net_pnl", 0.0)) > 0.0
        and int(row.get("train_trades", 0)) >= 10
        and float(row.get("train_total_net_pnl", 0.0)) > 0.0
        and float(row.get("recent_total_net_pnl", 0.0)) > 0.0
        and float(row.get("all_total_net_pnl", 0.0)) > 0.0
    )


def summary_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("strict_hard_pass")),
        bool(row.get("research_watch_pass")),
        float(row.get("all_total_net_pnl", 0.0)) > 0.0,
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("validation_win_rate", 0.0)),
        int(row.get("validation_trades", 0)),
        float(row.get("train_total_net_pnl", 0.0)),
    )


def write_report(path: Path, args: argparse.Namespace, rows: list[dict[str, Any]], split_date: str, recent_start: date) -> None:
    strict = [row for row in rows if bool(row.get("strict_hard_pass"))]
    watch = [row for row in rows if bool(row.get("research_watch_pass"))]
    best = rows[0] if rows else {}
    lines = [
        "# TQQQ Causal High-Volume Exhaustion Scan",
        "",
        "## Conclusion",
        "",
        f"- strict hard-pass rules: `{len(strict)}`",
        f"- research watch-pass rules: `{len(watch)}`",
        f"- tested rules: `{len(rows)}`",
        f"- split date: `{split_date}`; recent start: `{recent_start.isoformat()}`",
        f"- best rule: `{best.get('rule_key', '')}`",
        "",
        "## Top Rows",
        "",
        "| rule | specs | train trades | train net | valid trades | valid win | valid net | recent trades | recent win | recent net | all trades | all win | all net | worst day | hard | watch |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows[:25]:
        lines.append(
            "| "
            f"{row['rule_key']} | "
            f"{int(row['spec_count'])} | "
            f"{int(row['train_trades'])} | "
            f"${float(row['train_total_net_pnl']):,.2f} | "
            f"{int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{int(row['recent_trades'])} | "
            f"{float(row['recent_win_rate']):.1%} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"{int(row['all_trades'])} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"${float(row['all_worst_day']):,.2f} | "
            f"{row['strict_hard_pass']} | "
            f"{row['research_watch_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Rule Mechanics",
            "",
            "Every rule requires `volume_ratio_20` above a prior-session historical quantile, optionally combined with one or two causal context filters. Selection is first trigger per session, so no same-day best-score ranking is used.",
            "",
            "## Files",
            "",
            f"- dataset: `{args.dataset}`",
            f"- summary CSV: `{args.out_dir / 'high_volume_exhaustion_summary.csv'}`",
            f"- best trades: `{args.out_dir / 'high_volume_exhaustion_best_trades.csv'}`",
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
