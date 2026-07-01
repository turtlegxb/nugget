from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import validate_tqqq_online_noquota as nq  # noqa: E402
import validate_tqqq_online_noquota_flat as nf  # noqa: E402
import validate_tqqq_online_quota1 as q1  # noqa: E402
from mine_tqqq_quota_regime_ml import add_walk_forward_scores  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from optimize_tqqq_adaptive_exit import (  # noqa: E402
    EXTRA_EVENT_FIELDS,
    VARIANTS,
    build_adaptive_events,
    compute_feature_rows as compute_adaptive_feature_rows,
)
from optimize_tqqq_cutoff_exit_layer import flatten_metrics, simulate_raw_events, summarize  # noqa: E402
from optimize_tqqq_entry_filters import compute_feature_rows as compute_entry_feature_rows  # noqa: E402
from walkforward_tqqq_entry_filters import WALK_EVENT_FIELDS, FilterFamily, build_walkforward_events  # noqa: E402


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_score_threshold_sweep"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    thresholds = parse_thresholds(args.thresholds)

    sessions = q1.load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    date_ord = {session_date: index for index, session_date in enumerate(session_dates)}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scored, auc_values = build_scored_frame_multi(args, sessions, date_ord, session_dates, thresholds)
    exec_args = q1.build_exec_namespace(args)
    session_regimes = q1.build_session_regimes(sessions)
    cutoff_minutes = q1.parse_et_minutes(args.cutoff_et)
    entry_family = FilterFamily("touch_risk_balanced", "session_move_pct", ">=", 0.05)

    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        for mode in ("quota1_first", "noquota_flat"):
            if mode == "quota1_first":
                selected = q1.select_online_quota1(scored, threshold)
            else:
                selected = nq.select_online_noquota(scored, threshold)
            selection_stats = selection_summary(selected)
            signals = q1.build_execution_signals(selected, sessions)
            cutoff_signals = [
                signal for signal in signals if q1.et_minutes(str(signal["signal_time"])) <= cutoff_minutes
            ]

            market_trades, market_skips = nf.backtest_market_entries_flat(
                signals,
                sessions,
                exec_args,
                f"threshold_sweep_{mode}_market_q{threshold:.3f}",
            )
            touch_trades, touch_rows, touch_details, touch_skips = nf.backtest_limit_enriched_flat(
                signals,
                sessions,
                exec_args,
                strategy_key=f"threshold_sweep_{mode}_touch_ttl3_q{threshold:.3f}",
                anchor=args.limit_anchor,
                fill_mode=args.fill_mode,
                ttl_bars=args.ttl_bars,
            )
            cutoff_trades, cutoff_rows, cutoff_details, cutoff_skips = nf.backtest_limit_enriched_flat(
                cutoff_signals,
                sessions,
                exec_args,
                strategy_key=f"threshold_sweep_{mode}_touch_ttl3_cutoff_q{threshold:.3f}",
                anchor=args.limit_anchor,
                fill_mode=args.fill_mode,
                ttl_bars=args.ttl_bars,
            )
            rows.append(
                layer_row(
                    threshold,
                    mode,
                    "market",
                    [q1.asdict(trade) for trade in market_trades],
                    split_date,
                    recent_start,
                    selection_stats,
                    overlap_skips=market_skips,
                )
            )
            rows.append(
                layer_row(
                    threshold,
                    mode,
                    "touch_ttl3_cutoff1515",
                    cutoff_rows,
                    split_date,
                    recent_start,
                    selection_stats,
                    overlap_skips=cutoff_skips,
                )
            )

            if not cutoff_rows:
                rows.append(
                    empty_final_row(threshold, mode, selection_stats, "no cutoff fills")
                )
                continue

            raw_by_variant = {
                name: simulate_raw_events(cutoff_rows, sessions, spec)
                for name, spec in VARIANTS.items()
            }
            adaptive_feature_rows = compute_adaptive_feature_rows(cutoff_rows, sessions)
            if not adaptive_feature_rows:
                rows.append(
                    empty_final_row(threshold, mode, selection_stats, "no adaptive features")
                )
                continue

            adaptive_rule = q1.fixed_family_adaptive_rule(adaptive_feature_rows, split_date)
            adaptive_events, adaptive_switch_count = build_adaptive_events(
                raw_by_variant,
                adaptive_feature_rows,
                adaptive_rule,
                split_date,
            )
            adaptive_trades, adaptive_skips = nf.price_and_enrich_flat(
                adaptive_events,
                exec_args,
                strategy_key=f"threshold_sweep_{mode}_adaptive_q{threshold:.3f}",
                adverse_per_share=args.adverse_per_share,
                session_regimes=session_regimes,
                extra_fields=EXTRA_EVENT_FIELDS,
            )
            rows.append(
                layer_row(
                    threshold,
                    mode,
                    "adaptive",
                    adaptive_trades,
                    split_date,
                    recent_start,
                    selection_stats,
                    overlap_skips=adaptive_skips,
                    adaptive_switch_count=adaptive_switch_count,
                    adaptive_threshold=adaptive_rule.threshold,
                )
            )

            entry_feature_rows = compute_entry_feature_rows(adaptive_events, sessions, split_date)
            if not entry_feature_rows:
                rows.append(
                    empty_final_row(threshold, mode, selection_stats, "no entry-filter features")
                )
                continue
            base_events, rolling_events, fixed_events, folds = build_walkforward_events(
                adaptive_events,
                entry_feature_rows,
                session_dates,
                entry_family,
                train_sessions=args.entry_filter_train_sessions,
                test_sessions=args.entry_filter_test_sessions,
                min_train_events=args.entry_filter_min_train_events,
            )
            fixed_trades, fixed_skips = nf.price_and_enrich_flat(
                fixed_events,
                exec_args,
                strategy_key=f"threshold_sweep_{mode}_final_q{threshold:.3f}",
                adverse_per_share=args.adverse_per_share,
                session_regimes=session_regimes,
                extra_fields=WALK_EVENT_FIELDS,
            )
            rows.append(
                layer_row(
                    threshold,
                    mode,
                    "final_fixed_filter",
                    fixed_trades,
                    split_date,
                    recent_start,
                    selection_stats,
                    overlap_skips=fixed_skips,
                    adaptive_switch_count=adaptive_switch_count,
                    adaptive_threshold=adaptive_rule.threshold,
                    base_events_after_warmup=len(base_events),
                    fixed_events=len(fixed_events),
                    folds=len(folds),
                    first_fixed_threshold=folds[0]["fixed_initial_threshold"] if folds else "",
                )
            )

    rows.sort(key=lambda row: (row["mode"], row["threshold"], row["layer"]))
    summary_csv = args.out_dir / "score_threshold_sweep_summary.csv"
    write_rows(summary_csv, rows)

    final_rows = [row for row in rows if row["layer"] == "final_fixed_filter"]
    best_by_score = sorted(final_rows, key=final_sort_key, reverse=True)
    summary = {
        "data": str(args.data),
        "feature_cache": str(args.feature_cache),
        "out_dir": str(args.out_dir),
        "thresholds": thresholds,
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "walkforward_auc_mean": float(np.nanmean(auc_values)) if auc_values else math.nan,
        "walkforward_blocks": len(auc_values),
        "summary_csv": str(summary_csv),
        "report": str(args.out_dir / "score_threshold_sweep_report.md"),
        "top_final_rows": best_by_score[:20],
        "rows": rows,
    }
    (args.out_dir / "score_threshold_sweep_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "score_threshold_sweep_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep TQQQ causal score-floor thresholds.")
    parser.add_argument("--data", type=Path, default=nq.DEFAULT_DATA)
    parser.add_argument("--feature-cache", type=Path, default=nq.DEFAULT_FEATURE_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--thresholds", default="0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,0.975,0.99")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--side", default="long")
    parser.add_argument("--source-target", type=float, default=1.00)
    parser.add_argument("--source-stop", type=float, default=0.30)
    parser.add_argument("--source-hold", type=int, default=55)
    parser.add_argument("--exec-target", type=float, default=1.00)
    parser.add_argument("--exec-stop", type=float, default=0.30)
    parser.add_argument("--exec-hold", type=int, default=70)
    parser.add_argument("--profit-age", type=int, default=40)
    parser.add_argument("--profit-min-gross", type=float, default=0.20)
    parser.add_argument("--limit-anchor", default="close")
    parser.add_argument("--fill-mode", default="touch")
    parser.add_argument("--ttl-bars", type=int, default=3)
    parser.add_argument("--cutoff-et", default="15:15")
    parser.add_argument("--adverse-per-share", type=float, default=0.03)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--max-iter", type=int, default=160)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2", type=float, default=0.08)
    parser.add_argument("--entry-filter-train-sessions", type=int, default=120)
    parser.add_argument("--entry-filter-test-sessions", type=int, default=20)
    parser.add_argument("--entry-filter-min-train-events", type=int, default=30)
    return parser


def parse_thresholds(raw: str) -> list[float]:
    values = sorted({float(item.strip()) for item in raw.split(",") if item.strip()})
    for value in values:
        if not 0.0 < value < 1.0:
            raise ValueError(f"threshold must be between 0 and 1: {value}")
    return values


def build_scored_frame_multi(
    args: argparse.Namespace,
    sessions: dict[str, Any],
    date_ord: dict[str, int],
    dates: list[str],
    thresholds: list[float],
) -> tuple[pd.DataFrame, list[float]]:
    features = pd.read_csv(args.feature_cache)
    features = features[features["side"].eq(args.side)].reset_index(drop=True)
    features["date_ord"] = features["session_date"].map(date_ord)
    features = features.dropna(subset=["date_ord"]).reset_index(drop=True)
    features["date_ord"] = features["date_ord"].astype(int)
    feature_columns = q1.model_feature_columns(features)
    labeled = q1.label_probe_frame(
        features,
        sessions,
        target_per_share=args.source_target,
        stop_per_share=args.source_stop,
        max_hold_minutes=args.source_hold,
        commission_per_share_side=args.commission_per_share_side,
    )
    labeled["label_fast_target"] = labeled["label_outcome"].eq("target")
    labeled["label_win"] = labeled["label_fast_target"]
    return add_walk_forward_scores(labeled, feature_columns, dates, thresholds, args)


def selection_summary(selected: pd.DataFrame) -> dict[str, Any]:
    by_day = Counter(str(row.session_date) for row in selected.itertuples())
    return {
        "selected_signals": len(selected),
        "selected_days": len(by_day),
        "avg_signals_per_signal_day": len(selected) / len(by_day) if by_day else 0.0,
        "max_signals_per_day": max(by_day.values()) if by_day else 0,
    }


def layer_row(
    threshold: float,
    mode: str,
    layer: str,
    trades: list[dict[str, Any]],
    split_date: str,
    recent_start: date,
    selection_stats: dict[str, Any],
    *,
    overlap_skips: int,
    adaptive_switch_count: int | str = "",
    adaptive_threshold: float | str = "",
    base_events_after_warmup: int | str = "",
    fixed_events: int | str = "",
    folds: int | str = "",
    first_fixed_threshold: float | str = "",
) -> dict[str, Any]:
    metrics = summarize(trades, split_date, recent_start)
    row: dict[str, Any] = {
        "threshold": threshold,
        "mode": mode,
        "layer": layer,
        **selection_stats,
        "trades": len(trades),
        "overlap_skips": overlap_skips,
        "adaptive_switch_count": adaptive_switch_count,
        "adaptive_threshold": adaptive_threshold,
        "base_events_after_warmup": base_events_after_warmup,
        "fixed_events": fixed_events,
        "folds": folds,
        "first_fixed_threshold": first_fixed_threshold,
        **flatten_metrics(metrics),
    }
    return row


def empty_final_row(
    threshold: float,
    mode: str,
    selection_stats: dict[str, Any],
    notes: str,
) -> dict[str, Any]:
    row = layer_row(
        threshold,
        mode,
        "final_fixed_filter",
        [],
        "9999-12-31",
        date.max,
        selection_stats,
        overlap_skips=0,
    )
    row["notes"] = notes
    return row


def final_sort_key(row: dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("all_total_net_pnl", 0.0)),
        float(row.get("all_win_rate", 0.0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    final_rows = [row for row in summary["rows"] if row["layer"] == "final_fixed_filter"]
    lines = [
        "# TQQQ Score Threshold Sweep",
        "",
        "## Setup",
        "",
        "- Thresholds are train-window quantiles of walk-forward probability, not fixed probability values.",
        "- Modes: `quota1_first` is the first causal eligible signal per day; `noquota_flat` considers all eligible signals but skips while the account is already in a position.",
        "- Final layer includes close-touch TTL3 limit entry, 15:15 ET cutoff, adaptive exit, fixed-initial entry filter, and $0.03/share adverse exit stress.",
        "",
        "## Final Rows",
        "",
        "| mode | threshold | signals | days | avg/day | max/day | trades | all win | all net | valid win | valid net | recent win | recent net | worst day |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in final_rows:
        lines.append(
            "| "
            f"{row['mode']} | "
            f"{float(row['threshold']):.3f} | "
            f"{int(row['selected_signals'])} | "
            f"{int(row['selected_days'])} | "
            f"{float(row['avg_signals_per_signal_day']):.2f} | "
            f"{int(row['max_signals_per_day'])} | "
            f"{int(row['all_trades'])} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"{float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{float(row['recent_win_rate']):.1%} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"${float(row['all_worst_day']):,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['summary_csv']}`",
            f"- summary JSON: `{Path(summary['summary_csv']).with_suffix('.json')}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
