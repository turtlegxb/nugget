from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_tqqq_exit_stability import build_session_regimes, stability_checks  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from optimize_tqqq_cutoff_exit_layer import (  # noqa: E402
    DEFAULT_DATA,
    flatten_metrics,
    goal_checks,
    price_events,
    safe_file_stem,
    summarize,
)
from optimize_tqqq_entry_filters import (  # noqa: E402
    DEFAULT_THROUGH_EVENTS,
    DEFAULT_TOUCH_EVENTS,
    compute_feature_rows,
    event_key,
    format_threshold,
    read_source_events,
    regime_health,
)


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_entry_filter_walkforward"

WALK_EVENT_FIELDS = [
    "entry_filter",
    "entry_filter_type",
    "entry_filter_feature",
    "entry_filter_op",
    "entry_filter_quantile",
    "entry_filter_threshold",
    "entry_filter_feature_value",
    "entry_filter_threshold_source",
    "walkforward_fold",
    "walkforward_train_start",
    "walkforward_train_end",
    "walkforward_test_start",
    "walkforward_test_end",
    "walkforward_train_events",
]


@dataclass(frozen=True)
class FilterFamily:
    entry_case: str
    feature: str
    op: str
    quantile: float

    @property
    def label(self) -> str:
        op_label = "le" if self.op == "<=" else "ge"
        return f"{self.feature}_{op_label}_rolling_q{int(round(self.quantile * 100)):02d}"

    def applies(self, value: float, threshold: float) -> bool:
        if not math.isfinite(value):
            return False
        if self.op == "<=":
            return value <= threshold
        if self.op == ">=":
            return value >= threshold
        raise ValueError(f"Unknown op: {self.op}")

    def condition_text(self, threshold: float) -> str:
        return f"{self.feature} {self.op} {format_threshold(self.feature, threshold)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Walk-forward validation for selected TQQQ entry filter families."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--touch-events", type=Path, default=DEFAULT_TOUCH_EVENTS)
    parser.add_argument("--through-events", type=Path, default=DEFAULT_THROUGH_EVENTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--adverse-cents", default="0,0.03")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--min-train-events", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_regimes = build_session_regimes(sessions)
    adverse_values = parse_float_csv(args.adverse_cents)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_paths = {
        "touch_risk_balanced": args.touch_events,
        "through_risk_balanced": args.through_events,
    }
    families = {
        "touch_risk_balanced": FilterFamily("touch_risk_balanced", "session_move_pct", ">=", 0.05),
        "through_risk_balanced": FilterFamily("through_risk_balanced", "sofar_range_pct", "<=", 0.95),
    }

    overall_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    export_paths: dict[str, str] = {}

    for entry_case, source_path in source_paths.items():
        print(f"{entry_case}: building walk-forward events", flush=True)
        events = read_source_events(source_path)
        feature_rows = compute_feature_rows(events, sessions, split_date)
        family = families[entry_case]
        base_events, rolling_events, fixed_events, folds = build_walkforward_events(
            events,
            feature_rows,
            sorted(sessions),
            family,
            train_sessions=args.train_sessions,
            test_sessions=args.test_sessions,
            min_train_events=args.min_train_events,
        )
        fold_rows.extend(fold_result_rows(folds, entry_case, family))
        for adverse in adverse_values:
            base_trades = price_and_enrich(
                base_events,
                args,
                strategy_key=f"tqqq_entry_filter_walkforward|{entry_case}|base|adv={adverse:.2f}",
                adverse_per_share=adverse,
                session_regimes=session_regimes,
            )
            filtered_trades = price_and_enrich(
                rolling_events,
                args,
                strategy_key=f"tqqq_entry_filter_walkforward|{entry_case}|{family.label}|adv={adverse:.2f}",
                adverse_per_share=adverse,
                session_regimes=session_regimes,
            )
            fixed_trades = price_and_enrich(
                fixed_events,
                args,
                strategy_key=(
                    f"tqqq_entry_filter_walkforward|{entry_case}|"
                    f"{family.label}_fixed_initial|adv={adverse:.2f}"
                ),
                adverse_per_share=adverse,
                session_regimes=session_regimes,
            )
            overall_rows.append(
                overall_result_row(
                    base_trades,
                    entry_case,
                    "walk_base",
                    "base_after_warmup",
                    adverse,
                    split_date,
                    recent_start,
                    opportunities=len(base_events),
                    kept_events=len(base_events),
                    family=family,
                )
            )
            overall_rows.append(
                overall_result_row(
                    filtered_trades,
                    entry_case,
                    "walk_rolling",
                    family.label,
                    adverse,
                    split_date,
                    recent_start,
                    opportunities=len(base_events),
                    kept_events=len(rolling_events),
                    family=family,
                )
            )
            overall_rows.append(
                overall_result_row(
                    fixed_trades,
                    entry_case,
                    "walk_fixed_initial",
                    f"{family.label}_fixed_initial",
                    adverse,
                    split_date,
                    recent_start,
                    opportunities=len(base_events),
                    kept_events=len(fixed_events),
                    family=family,
                )
            )
            if adverse in {0.0, 0.03}:
                for name, trades in [
                    ("base", base_trades),
                    ("rolling", filtered_trades),
                    ("fixed_initial", fixed_trades),
                ]:
                    stem = safe_file_stem(f"{entry_case}|{name}|{family.label}|adv{adverse:.2f}")
                    path = args.out_dir / f"{stem}_trades.csv"
                    write_rows(path, trades)
                    export_paths[f"{entry_case}|{name}|adv{adverse:.2f}"] = str(path)

    overall_rows.sort(key=lambda row: (row["entry_case"], row["adverse_per_share"], row["row_type"]))
    fold_rows.sort(key=lambda row: (row["entry_case"], row["fold_index"], row["row_type"]))
    overall_path = args.out_dir / "walkforward_entry_filter_overall.csv"
    folds_path = args.out_dir / "walkforward_entry_filter_folds.csv"
    write_rows(overall_path, overall_rows)
    write_rows(folds_path, fold_rows)

    report_path = args.out_dir / "walkforward_entry_filter_report.md"
    write_report(report_path, args, overall_rows, fold_rows, export_paths, split_date, recent_start)
    summary = {
        "data": str(args.data),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "overall_csv": str(overall_path),
        "folds_csv": str(folds_path),
        "report": str(report_path),
        "export_paths": export_paths,
        "overall_rows": overall_rows,
    }
    (args.out_dir / "walkforward_entry_filter_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_walkforward_events(
    events: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    session_dates: list[str],
    family: FilterFamily,
    *,
    train_sessions: int,
    test_sessions: int,
    min_train_events: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows_by_date: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for event, feature_row in zip(events, feature_rows, strict=True):
        rows_by_date[str(event["session_date"])].append((event, feature_row))

    base_events: list[dict[str, Any]] = []
    rolling_events: list[dict[str, Any]] = []
    fixed_events: list[dict[str, Any]] = []
    folds: list[dict[str, Any]] = []
    fold_index = 0
    fixed_threshold: float | None = None
    for test_start in range(train_sessions, len(session_dates), test_sessions):
        train_dates = session_dates[test_start - train_sessions : test_start]
        test_dates = session_dates[test_start : min(len(session_dates), test_start + test_sessions)]
        if not test_dates:
            continue
        train_values = [
            float(feature_row[family.feature])
            for session_date in train_dates
            for _, feature_row in rows_by_date.get(session_date, [])
            if math.isfinite(float(feature_row[family.feature]))
        ]
        test_pairs = [
            pair
            for session_date in test_dates
            for pair in rows_by_date.get(session_date, [])
        ]
        if len(train_values) < min_train_events or not test_pairs:
            continue
        fold_index += 1
        threshold = float(pd.Series(train_values).quantile(family.quantile))
        if fixed_threshold is None:
            fixed_threshold = threshold
        fold_base = []
        fold_rolling = []
        fold_fixed = []
        for event, feature_row in test_pairs:
            feature_value = float(feature_row[family.feature])
            annotated_base = annotate_walk_event(
                event,
                feature_row,
                family,
                threshold,
                fold_index,
                train_dates,
                test_dates,
                len(train_values),
                kept=True,
                row_type="walk_base",
            )
            fold_base.append(annotated_base)
            if family.applies(feature_value, threshold):
                fold_rolling.append(
                    annotate_walk_event(
                        event,
                        feature_row,
                        family,
                        threshold,
                        fold_index,
                        train_dates,
                        test_dates,
                        len(train_values),
                        kept=True,
                        row_type="walk_rolling",
                    )
                )
            if fixed_threshold is not None and family.applies(feature_value, fixed_threshold):
                fold_fixed.append(
                    annotate_walk_event(
                        event,
                        feature_row,
                        family,
                        fixed_threshold,
                        fold_index,
                        train_dates,
                        test_dates,
                        len(train_values),
                        kept=True,
                        row_type="walk_fixed_initial",
                    )
                )
        base_events.extend(fold_base)
        rolling_events.extend(fold_rolling)
        fixed_events.extend(fold_fixed)
        folds.append(
            {
                "entry_case": family.entry_case,
                "fold_index": fold_index,
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
                "train_events": len(train_values),
                "base_events": len(fold_base),
                "rolling_events": len(fold_rolling),
                "rolling_skipped_events": len(fold_base) - len(fold_rolling),
                "rolling_keep_pct": len(fold_rolling) / len(fold_base) if fold_base else 0.0,
                "fixed_initial_events": len(fold_fixed),
                "fixed_initial_skipped_events": len(fold_base) - len(fold_fixed),
                "fixed_initial_keep_pct": len(fold_fixed) / len(fold_base) if fold_base else 0.0,
                "feature": family.feature,
                "op": family.op,
                "quantile": family.quantile,
                "threshold": threshold,
                "fixed_initial_threshold": fixed_threshold,
                "condition": family.condition_text(threshold),
                "fixed_initial_condition": family.condition_text(fixed_threshold),
            }
        )
    return base_events, rolling_events, fixed_events, folds


def annotate_walk_event(
    event: dict[str, Any],
    feature_row: dict[str, Any],
    family: FilterFamily,
    threshold: float,
    fold_index: int,
    train_dates: list[str],
    test_dates: list[str],
    train_events: int,
    *,
    kept: bool,
    row_type: str,
) -> dict[str, Any]:
    feature_value = float(feature_row[family.feature])
    row = dict(event)
    row.update(
        {
            "entry_filter": family.label if row_type != "walk_base" else "walk_base",
            "entry_filter_type": row_type,
            "entry_filter_feature": family.feature,
            "entry_filter_op": family.op,
            "entry_filter_quantile": family.quantile,
            "entry_filter_threshold": round(threshold, 8),
            "entry_filter_feature_value": round(feature_value, 8),
            "entry_filter_threshold_source": "rolling_train",
            "walkforward_fold": fold_index,
            "walkforward_train_start": train_dates[0],
            "walkforward_train_end": train_dates[-1],
            "walkforward_test_start": test_dates[0],
            "walkforward_test_end": test_dates[-1],
            "walkforward_train_events": train_events,
            "walkforward_kept": kept,
        }
    )
    return row


def price_and_enrich(
    events: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    strategy_key: str,
    adverse_per_share: float,
    session_regimes: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    trades = price_events(events, args, strategy_key=strategy_key, adverse_per_share=adverse_per_share)
    extras_by_key = {
        event_key(event): {field: event.get(field, "") for field in WALK_EVENT_FIELDS}
        for event in events
    }
    for trade in trades:
        trade.update(extras_by_key.get(event_key(trade), {}))
        session_date = str(trade["session_date"])
        regime = session_regimes.get(session_date, {})
        trade["month"] = session_date[:7]
        trade["vol_regime"] = regime.get("vol_regime", "unknown")
        trade["session_range_pct"] = regime.get("range_pct", "")
        trade["session_day_return"] = regime.get("day_return", "")
    return trades


def overall_result_row(
    trades: list[dict[str, Any]],
    entry_case: str,
    row_type: str,
    filter_name: str,
    adverse: float,
    split_date: str,
    recent_start: date,
    *,
    opportunities: int,
    kept_events: int,
    family: FilterFamily,
) -> dict[str, Any]:
    metrics = summarize(trades, split_date, recent_start)
    row: dict[str, Any] = {
        "entry_case": entry_case,
        "row_type": row_type,
        "filter_name": filter_name,
        "filter_family": family.label,
        "feature": family.feature,
        "op": family.op,
        "quantile": family.quantile,
        "adverse_per_share": adverse,
        "entry_opportunities": opportunities,
        "kept_events": kept_events,
        "keep_pct": kept_events / opportunities if opportunities else 0.0,
        **flatten_metrics(metrics),
    }
    row.update(goal_checks(row))
    row.update(stability_checks(trades))
    row.update(regime_health(trades))
    row.update(path_checks(trades))
    return row


def fold_result_rows(
    folds: list[dict[str, Any]],
    entry_case: str,
    family: FilterFamily,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in folds:
        rows.append({**fold, "row_type": "fold_threshold", "filter_family": family.label})
    return rows


def path_checks(trades: list[dict[str, Any]]) -> dict[str, Any]:
    by_fold: dict[str, float] = defaultdict(float)
    by_fold_count: dict[str, int] = defaultdict(int)
    for trade in trades:
        fold = str(trade.get("walkforward_fold", ""))
        by_fold[fold] += float(trade["net_pnl"])
        by_fold_count[fold] += 1
    values = list(by_fold.values())
    positive = sum(1 for value in values if value > 0)
    return {
        "walk_folds": len(values),
        "positive_folds": positive,
        "negative_folds": sum(1 for value in values if value < 0),
        "positive_fold_rate": positive / len(values) if values else 0.0,
        "worst_fold": min([0.0, *values]) if values else 0.0,
        "best_fold": max(values) if values else 0.0,
    }


def write_report(
    path: Path,
    args: argparse.Namespace,
    overall_rows: list[dict[str, Any]],
    fold_rows: list[dict[str, Any]],
    export_paths: dict[str, str],
    split_date: str,
    recent_start: date,
) -> None:
    stress_rows = [row for row in overall_rows if abs(float(row["adverse_per_share"]) - 0.03) < 1e-9]
    lines = [
        "# TQQQ Entry Filter Walk-Forward Validation",
        "",
        f"- data: `{args.data}`",
        f"- touch source events: `{args.touch_events}`",
        f"- through source events: `{args.through_events}`",
        f"- split date: {split_date}",
        f"- recent start: {recent_start.isoformat()}",
        f"- train/test windows: {args.train_sessions}/{args.test_sessions} sessions",
        "- each test fold recalculates the filter threshold from prior-window signal rows only",
        "- trades are concatenated and repriced once, so equity/share sizing changes after skipped trades are included",
        "",
        "## Overall 3c Stress",
        "",
        "| entry | row | keep | trades | win | payoff | all net | validation net | recent trades | recent win | recent net | time_exit | low time_exit | positive folds | worst fold | worst month |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in stress_rows:
        lines.append(overall_table_row(row))

    lines.extend(
        [
            "",
            "## Fold Thresholds",
            "",
            "| entry | fold | train | test | train events | rolling threshold | rolling keep | fixed threshold | fixed keep | test events |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in fold_rows:
        lines.append(
            "| "
            f"{row['entry_case']} | "
            f"{int(row['fold_index'])} | "
            f"{row['train_start']}..{row['train_end']} | "
            f"{row['test_start']}..{row['test_end']} | "
            f"{int(row['train_events'])} | "
            f"{format_threshold(str(row['feature']), float(row['threshold']))} | "
            f"{float(row['rolling_keep_pct']):.1%} | "
            f"{format_threshold(str(row['feature']), float(row['fixed_initial_threshold']))} | "
            f"{float(row['fixed_initial_keep_pct']):.1%} | "
            f"{int(row['base_events'])} |"
        )

    lines.extend(["", "## Exported Trade Files", ""])
    for key, value in sorted(export_paths.items()):
        lines.append(f"- {key}: `{value}`")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This is a harder validation than the static filter report because thresholds move using only past data.",
            "- A filtered row is useful only if it improves the repriced path while keeping enough trades and not concentrating the gains in one fold.",
            "- If walk-forward improvement survives but recent skips remove a large winner, the production rule should be monitored rather than blindly promoted.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def overall_table_row(row: dict[str, Any]) -> str:
    return (
        "| "
        f"{row['entry_case']} | "
        f"{row['row_type']} | "
        f"{float(row['keep_pct']):.1%} | "
        f"{int(row['all_trades'])} | "
        f"{float(row['all_win_rate']):.1%} | "
        f"{float(row['all_payoff_ratio']):.2f} | "
        f"${float(row['all_total_net_pnl']):,.2f} | "
        f"${float(row['validation_total_net_pnl']):,.2f} | "
        f"{int(row['recent_trades'])} | "
        f"{float(row['recent_win_rate']):.1%} | "
        f"${float(row['recent_total_net_pnl']):,.2f} | "
        f"{float(row['all_time_exit_pct']):.1%} | "
        f"{float(row['low_range_time_exit_pct']):.1%} | "
        f"{int(row['positive_folds'])}/{int(row['walk_folds'])} | "
        f"${float(row['worst_fold']):,.2f} | "
        f"${float(row['worst_month']):,.2f} |"
    )


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
