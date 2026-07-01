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

from nugget.strategy_research import load_rth_sessions  # noqa: E402
from audit_tqqq_exit_stability import build_session_regimes, stability_checks  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from optimize_tqqq_cutoff_exit_layer import (  # noqa: E402
    DEFAULT_DATA,
    flatten_metrics,
    goal_checks,
    price_events,
    safe_file_stem,
    summarize,
)


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_entry_filter"
DEFAULT_TOUCH_EVENTS = (
    ROOT_DIR
    / "data/research/tqqq_adaptive_exit/"
    / "touch_risk_balanced_adaptive_last60_range_pct_below_q15_1p342pct_to_fallback_timeexit_adv0p00_trades.csv"
)
DEFAULT_THROUGH_EVENTS = (
    ROOT_DIR
    / "data/research/tqqq_adaptive_exit/"
    / "through_0p01_risk_balanced_adaptive_last60_range_pct_below_q20_1p587pct_to_fallback_timeexit_adv0p00_trades.csv"
)

FEATURES = [
    "minute",
    "signal_range_pct",
    "close_pos",
    "bar_move_pct",
    "body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "volume_ratio",
    "vwap_distance_pct",
    "ema_diff_pct",
    "session_move_pct",
    "prev_3_move_pct",
    "prev_5_move_pct",
    "prev_10_move_pct",
    "prev_15_move_pct",
    "prev_30_move_pct",
    "prev_60_move_pct",
    "last15_range_pct",
    "last30_range_pct",
    "last60_range_pct",
    "sofar_range_pct",
    "distance_from_sofar_high_pct",
    "distance_from_sofar_low_pct",
    "opening_range_30_pct",
]

EXTRA_EVENT_FIELDS = [
    "entry_filter",
    "entry_filter_type",
    "entry_filter_feature",
    "entry_filter_op",
    "entry_filter_quantile",
    "entry_filter_threshold",
    "entry_filter_feature_value",
    "entry_filter_threshold_source",
]


@dataclass(frozen=True)
class EntryFilter:
    feature: str
    op: str
    quantile: float
    threshold: float

    @property
    def name(self) -> str:
        op_label = "le" if self.op == "<=" else "ge"
        return f"{self.feature}_{op_label}_q{int(round(self.quantile * 100)):02d}_{self.threshold:.6g}".replace(
            "-",
            "m",
        ).replace(".", "p")

    def applies(self, value: float) -> bool:
        if not math.isfinite(value):
            return False
        if self.op == "<=":
            return value <= self.threshold
        if self.op == ">=":
            return value >= self.threshold
        raise ValueError(f"Unknown op: {self.op}")

    def condition_text(self) -> str:
        return f"{self.feature} {self.op} {format_threshold(self.feature, self.threshold)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search causal TQQQ entry filters on fixed exit paths.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--touch-events", type=Path, default=DEFAULT_TOUCH_EVENTS)
    parser.add_argument("--through-events", type=Path, default=DEFAULT_THROUGH_EVENTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--adverse-cents", default="0,0.03")
    parser.add_argument("--quantiles", default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95")
    parser.add_argument("--min-keep-pct", type=float, default=0.60)
    parser.add_argument("--min-recent-trades", type=int, default=15)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_regimes = build_session_regimes(sessions)
    adverse_values = parse_float_csv(args.adverse_cents)
    quantiles = parse_float_csv(args.quantiles)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    export_paths: dict[str, str] = {}
    prepared: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[EntryFilter]]] = {}

    for entry_case, source_path in [
        ("touch_risk_balanced", args.touch_events),
        ("through_risk_balanced", args.through_events),
    ]:
        print(f"{entry_case}: preparing events and features", flush=True)
        events = read_source_events(source_path)
        feature_rows = compute_feature_rows(events, sessions, split_date)
        filters = build_filters(feature_rows, split_date, quantiles)
        prepared[entry_case] = (events, feature_rows, filters)

        for adverse in adverse_values:
            base_events = annotate_events(events, feature_rows, None, split_date)
            trades = price_and_enrich(
                base_events,
                args,
                strategy_key=f"tqqq_entry_filter|{entry_case}|no_filter|adv={adverse:.2f}",
                adverse_per_share=adverse,
                session_regimes=session_regimes,
            )
            rows.append(
                result_row(
                    trades,
                    entry_case,
                    "none",
                    "no_filter",
                    adverse,
                    split_date,
                    recent_start,
                    entry_opportunities=len(events),
                    kept_events=len(events),
                    min_recent_trades=args.min_recent_trades,
                )
            )

        print(f"{entry_case}: testing {len(filters)} single filters", flush=True)
        for index, entry_filter in enumerate(filters, start=1):
            if index == 1 or index % 100 == 0:
                print(f"{entry_case}: filter {index}/{len(filters)}", flush=True)
            filtered_events = annotate_events(events, feature_rows, entry_filter, split_date)
            if len(filtered_events) < len(events) * args.min_keep_pct:
                continue
            for adverse in adverse_values:
                trades = price_and_enrich(
                    filtered_events,
                    args,
                    strategy_key=f"tqqq_entry_filter|{entry_case}|{entry_filter.name}|adv={adverse:.2f}",
                    adverse_per_share=adverse,
                    session_regimes=session_regimes,
                )
                rows.append(
                    result_row(
                        trades,
                        entry_case,
                        "single",
                        entry_filter.name,
                        adverse,
                        split_date,
                        recent_start,
                        entry_opportunities=len(events),
                        kept_events=len(filtered_events),
                        entry_filter=entry_filter,
                        min_recent_trades=args.min_recent_trades,
                    )
                )

    rows.sort(key=sort_key, reverse=True)
    selected = select_filters(rows, args.min_recent_trades)
    for row in selected:
        entry_case = str(row["entry_case"])
        events, feature_rows, filters = prepared[entry_case]
        filter_by_name = {entry_filter.name: entry_filter for entry_filter in filters}
        entry_filter = filter_by_name[str(row["filter_name"])]
        filtered_events = annotate_events(events, feature_rows, entry_filter, split_date)
        for adverse in sorted(set([0.0, 0.03, *adverse_values])):
            trades = price_and_enrich(
                filtered_events,
                args,
                strategy_key=f"tqqq_entry_filter|{entry_case}|selected|{entry_filter.name}|adv={adverse:.2f}",
                adverse_per_share=adverse,
                session_regimes=session_regimes,
            )
            stem = safe_file_stem(f"{entry_case}|selected|{entry_filter.name}|adv{adverse:.2f}")
            out_path = args.out_dir / f"{stem}_trades.csv"
            write_rows(out_path, trades)
            export_paths[f"{entry_case}|selected|adv{adverse:.2f}"] = str(out_path)

    summary_path = args.out_dir / "entry_filter_summary.csv"
    write_rows(summary_path, rows)
    report_path = args.out_dir / "entry_filter_report.md"
    write_report(report_path, args, rows, selected, export_paths, split_date, recent_start)
    summary = {
        "data": str(args.data),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "summary_csv": str(summary_path),
        "report": str(report_path),
        "selected": selected,
        "export_paths": export_paths,
        "top_rows": rows[:20],
    }
    (args.out_dir / "entry_filter_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def read_source_events(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(path)
    frame = frame.sort_values(["session_date", "entry_time"]).reset_index(drop=True)
    events: list[dict[str, Any]] = []
    for row in frame.to_dict("records"):
        event = dict(row)
        event["exit"] = float(row.get("original_exit", row["exit"]))
        event["gross_per_share"] = float(event["exit"]) - float(event["entry"])
        event["exit_adverse_per_share"] = 0.0
        events.append(event)
    return events


def compute_feature_rows(
    events: list[dict[str, Any]],
    sessions: dict[str, Any],
    split_date: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in events:
        session_date = str(event["session_date"])
        session = sessions[session_date]
        signal_index = bounded_index(int(event["signal_index"]), len(session))
        close = float(session.close[signal_index])
        open_price = float(session.open[signal_index])
        high = float(session.high[signal_index])
        low = float(session.low[signal_index])
        signal_range = max(0.0, high - low)
        body = abs(close - open_price)
        sofar_high = max(float(value) for value in session.high[: signal_index + 1])
        sofar_low = min(float(value) for value in session.low[: signal_index + 1])
        opening_high = max(float(value) for value in session.high[: min(30, len(session))])
        opening_low = min(float(value) for value in session.low[: min(30, len(session))])
        row = {
            "session_date": session_date,
            "signal_index": signal_index,
            "entry_index": int(event["entry_index"]),
            "threshold_source": "train" if session_date < split_date else "fixed_from_train",
            "minute": float(session.minute[signal_index]),
            "signal_range_pct": signal_range / close if close else 0.0,
            "close_pos": 0.5 if signal_range <= 0 else (close - low) / signal_range,
            "bar_move_pct": (close - open_price) / open_price if open_price else 0.0,
            "body_pct": body / close if close else 0.0,
            "upper_wick_pct": max(0.0, high - max(open_price, close)) / close if close else 0.0,
            "lower_wick_pct": max(0.0, min(open_price, close) - low) / close if close else 0.0,
            "volume_ratio": safe_value(session.volume_ratio_20, signal_index),
            "vwap_distance_pct": (close - safe_value(session.vwap, signal_index)) / close if close else 0.0,
            "ema_diff_pct": (safe_value(session.ema[9], signal_index) - safe_value(session.ema[21], signal_index)) / close
            if close
            else 0.0,
            "session_move_pct": (close - float(session.open[0])) / float(session.open[0]) if float(session.open[0]) else 0.0,
            "prev_3_move_pct": previous_move_pct(session, signal_index, 3),
            "prev_5_move_pct": previous_move_pct(session, signal_index, 5),
            "prev_10_move_pct": previous_move_pct(session, signal_index, 10),
            "prev_15_move_pct": previous_move_pct(session, signal_index, 15),
            "prev_30_move_pct": previous_move_pct(session, signal_index, 30),
            "prev_60_move_pct": previous_move_pct(session, signal_index, 60),
            "last15_range_pct": window_range_pct(session, signal_index, 15),
            "last30_range_pct": window_range_pct(session, signal_index, 30),
            "last60_range_pct": window_range_pct(session, signal_index, 60),
            "sofar_range_pct": (sofar_high - sofar_low) / close if close else 0.0,
            "distance_from_sofar_high_pct": (sofar_high - close) / close if close else 0.0,
            "distance_from_sofar_low_pct": (close - sofar_low) / close if close else 0.0,
            "opening_range_30_pct": (opening_high - opening_low) / close if close else 0.0,
        }
        rows.append(row)
    return rows


def build_filters(
    feature_rows: list[dict[str, Any]],
    split_date: str,
    quantiles: list[float],
) -> list[EntryFilter]:
    filters: list[EntryFilter] = []
    for feature in FEATURES:
        train_values = [
            float(row[feature])
            for row in feature_rows
            if str(row["session_date"]) < split_date and math.isfinite(float(row[feature]))
        ]
        if not train_values:
            continue
        series = pd.Series(train_values)
        for quantile in quantiles:
            threshold = float(series.quantile(quantile))
            filters.append(EntryFilter(feature, "<=", quantile, threshold))
            filters.append(EntryFilter(feature, ">=", quantile, threshold))
    return filters


def annotate_events(
    events: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    entry_filter: EntryFilter | None,
    split_date: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for event, feature_row in zip(events, feature_rows, strict=True):
        row = dict(event)
        if entry_filter is None:
            row.update(
                {
                    "entry_filter": "no_filter",
                    "entry_filter_type": "none",
                    "entry_filter_feature": "",
                    "entry_filter_op": "",
                    "entry_filter_quantile": "",
                    "entry_filter_threshold": "",
                    "entry_filter_feature_value": "",
                    "entry_filter_threshold_source": "",
                }
            )
            out.append(row)
            continue

        value = float(feature_row[entry_filter.feature])
        if not entry_filter.applies(value):
            continue
        row.update(
            {
                "entry_filter": entry_filter.name,
                "entry_filter_type": "single",
                "entry_filter_feature": entry_filter.feature,
                "entry_filter_op": entry_filter.op,
                "entry_filter_quantile": entry_filter.quantile,
                "entry_filter_threshold": round(entry_filter.threshold, 8),
                "entry_filter_feature_value": round(value, 8),
                "entry_filter_threshold_source": "train"
                if str(feature_row["session_date"]) < split_date
                else "fixed_from_train",
            }
        )
        out.append(row)
    return out


def price_and_enrich(
    events: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    strategy_key: str,
    adverse_per_share: float,
    session_regimes: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    trades = price_events(events, args, strategy_key=strategy_key, adverse_per_share=adverse_per_share)
    extras_by_key = {event_key(event): {field: event.get(field, "") for field in EXTRA_EVENT_FIELDS} for event in events}
    for trade in trades:
        trade.update(extras_by_key.get(event_key(trade), {}))
        session_date = str(trade["session_date"])
        regime = session_regimes.get(session_date, {})
        trade["month"] = session_date[:7]
        trade["vol_regime"] = regime.get("vol_regime", "unknown")
        trade["session_range_pct"] = regime.get("range_pct", "")
        trade["session_day_return"] = regime.get("day_return", "")
    return trades


def result_row(
    trades: list[dict[str, Any]],
    entry_case: str,
    filter_type: str,
    filter_name: str,
    adverse: float,
    split_date: str,
    recent_start: date,
    *,
    entry_opportunities: int,
    kept_events: int,
    min_recent_trades: int,
    entry_filter: EntryFilter | None = None,
) -> dict[str, Any]:
    metrics = summarize(trades, split_date, recent_start)
    row: dict[str, Any] = {
        "entry_case": entry_case,
        "filter_type": filter_type,
        "filter_name": filter_name,
        "filter_condition": entry_filter.condition_text() if entry_filter else "no_filter",
        "feature": entry_filter.feature if entry_filter else "",
        "op": entry_filter.op if entry_filter else "",
        "quantile": entry_filter.quantile if entry_filter else "",
        "threshold": entry_filter.threshold if entry_filter else "",
        "adverse_per_share": adverse,
        "entry_opportunities": entry_opportunities,
        "kept_events": kept_events,
        "keep_pct": kept_events / entry_opportunities if entry_opportunities else 0.0,
        **flatten_metrics(metrics),
    }
    row.update(goal_checks(row))
    row["pass_recent_count"] = int(row.get("recent_trades", 0)) >= min_recent_trades
    row["filter_shape_pass"] = bool(row["goal_shape_pass"]) and bool(row["pass_recent_count"])
    row.update(stability_checks(trades))
    row.update(regime_health(trades))
    row["selection_score"] = selection_score(row)
    return row


def select_filters(rows: list[dict[str, Any]], min_recent_trades: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for entry_case in sorted({str(row["entry_case"]) for row in rows}):
        base = next(
            row
            for row in rows
            if str(row["entry_case"]) == entry_case
            and str(row["filter_type"]) == "none"
            and abs(float(row["adverse_per_share"]) - 0.03) < 1e-9
        )
        candidates = [
            row
            for row in rows
            if str(row["entry_case"]) == entry_case
            and str(row["filter_type"]) == "single"
            and abs(float(row["adverse_per_share"]) - 0.03) < 1e-9
            and bool(row.get("filter_shape_pass", False))
            and int(row.get("recent_trades", 0)) >= min_recent_trades
            and float(row.get("all_trades", 0)) >= 0.60 * float(base["all_trades"])
        ]
        improving = [
            row
            for row in candidates
            if float(row["validation_total_net_pnl"]) >= float(base["validation_total_net_pnl"])
            and float(row["recent_total_net_pnl"]) >= float(base["recent_total_net_pnl"]) - 150.0
            and float(row["all_total_net_pnl"]) >= float(base["all_total_net_pnl"]) - 250.0
        ]
        if not improving:
            improving = [
                row
                for row in candidates
                if float(row["recent_win_rate"]) >= float(base["recent_win_rate"])
                and float(row["all_time_exit_pct"]) <= float(base["all_time_exit_pct"])
            ]
        improving.sort(
            key=lambda row: (
                float(row.get("selection_score", -1e9)),
                float(row.get("validation_total_net_pnl", 0.0)),
                float(row.get("recent_total_net_pnl", 0.0)),
            ),
            reverse=True,
        )
        if improving:
            selected.append(improving[0])
    return selected


def write_report(
    path: Path,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    export_paths: dict[str, str],
    split_date: str,
    recent_start: date,
) -> None:
    stress_rows = [row for row in rows if abs(float(row["adverse_per_share"]) - 0.03) < 1e-9]
    base_rows = [row for row in stress_rows if row["filter_type"] == "none"]
    base_rows.sort(key=lambda row: row["entry_case"])
    passing = [row for row in stress_rows if row["filter_type"] != "none" and bool(row.get("filter_shape_pass", False))]
    passing.sort(key=lambda row: float(row.get("selection_score", -1e9)), reverse=True)
    lines = [
        "# TQQQ Entry Filter Search",
        "",
        f"- data: `{args.data}`",
        f"- touch source events: `{args.touch_events}`",
        f"- through source events: `{args.through_events}`",
        f"- split date: {split_date}",
        f"- recent start: {recent_start.isoformat()}",
        "- base strategy: risk-balanced adaptive exit, then optional causal single-condition entry filter",
        "- filter thresholds are estimated on training rows only and applied unchanged to validation/recent rows",
        "- acceptance benchmark shown here is 3c adverse exit stress",
        "",
        "## Base 3c Rows",
        "",
        "| entry | trades | win | payoff | all net | validation net | recent trades | recent win | recent net | time_exit | low time_exit | worst month |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in base_rows:
        lines.append(report_row(row, include_condition=False))

    lines.extend(
        [
            "",
            "## Selected 3c Filters",
            "",
            "| entry | condition | keep | trades | win | payoff | all net | validation net | recent trades | recent win | recent net | time_exit | low time_exit | worst month |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in selected:
        lines.append(report_row(row, include_condition=True))

    lines.extend(
        [
            "",
            "## Top Passing 3c Filters",
            "",
            "| entry | condition | keep | all net | validation net | recent net | win | payoff | time_exit | low time_exit | recent trades |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in passing[:24]:
        lines.append(
            "| "
            f"{row['entry_case']} | "
            f"`{row['filter_condition']}` | "
            f"{float(row['keep_pct']):.1%} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"{float(row['all_payoff_ratio']):.2f} | "
            f"{float(row['all_time_exit_pct']):.1%} | "
            f"{float(row['low_range_time_exit_pct']):.1%} | "
            f"{int(row['recent_trades'])} |"
        )

    lines.extend(["", "## Exported Trade Files", ""])
    for key, value in sorted(export_paths.items()):
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This tests entry filtering as execution manufacturing: fewer orders, recalculated equity, same exit and same 3c adverse exit stress.",
            "- A passing filter is still behavioral, not deterministic. It should be paper-traded before replacing the simpler risk-balanced base.",
            "- The danger is overfitting small samples; prefer filters that improve validation/recent behavior while keeping most trades.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def report_row(row: dict[str, Any], *, include_condition: bool) -> str:
    first_cols = (
        f"{row['entry_case']} | `{row['filter_condition']}` | {float(row['keep_pct']):.1%} | "
        if include_condition
        else f"{row['entry_case']} | "
    )
    return (
        "| "
        f"{first_cols}"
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
        f"${float(row['worst_month']):,.2f} |"
    )


def regime_health(trades: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trade in trades:
        grouped[str(trade.get("vol_regime", "unknown"))].append(trade)

    def metric(regime: str, key: str) -> float:
        subset = grouped.get(regime, [])
        if not subset:
            return 0.0
        wins = sum(1 for trade in subset if float(trade["net_pnl"]) > 0)
        time_exits = sum(1 for trade in subset if str(trade["outcome"]) == "time_exit")
        total_net = sum(float(trade["net_pnl"]) for trade in subset)
        if key == "win_rate":
            return wins / len(subset)
        if key == "time_exit_pct":
            return time_exits / len(subset)
        if key == "total_net_pnl":
            return total_net
        if key == "trades":
            return float(len(subset))
        raise ValueError(key)

    return {
        "low_range_trades": metric("low_range", "trades"),
        "low_range_win_rate": metric("low_range", "win_rate"),
        "low_range_time_exit_pct": metric("low_range", "time_exit_pct"),
        "low_range_total_net_pnl": metric("low_range", "total_net_pnl"),
        "high_range_trades": metric("high_range", "trades"),
        "high_range_win_rate": metric("high_range", "win_rate"),
        "high_range_time_exit_pct": metric("high_range", "time_exit_pct"),
        "high_range_total_net_pnl": metric("high_range", "total_net_pnl"),
    }


def selection_score(row: dict[str, Any]) -> float:
    if not bool(row.get("filter_shape_pass", False)):
        return -1e9
    return (
        0.45 * float(row.get("validation_total_net_pnl", 0.0))
        + 0.30 * float(row.get("recent_total_net_pnl", 0.0))
        + 0.20 * float(row.get("all_total_net_pnl", 0.0))
        + 1800.0 * float(row.get("all_win_rate", 0.0))
        + 900.0 * float(row.get("all_payoff_ratio", 0.0))
        - 4000.0 * float(row.get("all_time_exit_pct", 0.0))
        + 500.0 * float(row.get("keep_pct", 0.0))
    )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        abs(float(row["adverse_per_share"]) - 0.03) < 1e-9,
        bool(row.get("filter_shape_pass", False)),
        float(row.get("selection_score", -1e9)),
        float(row.get("validation_total_net_pnl", 0.0)),
    )


def previous_move_pct(session: Any, index: int, lookback: int) -> float:
    start = max(0, index - lookback)
    start_close = float(session.close[start])
    end_close = float(session.close[index])
    return (end_close - start_close) / start_close if start_close else 0.0


def window_range_pct(session: Any, end_index: int, bars: int) -> float:
    start_index = max(0, end_index - bars + 1)
    high = max(float(value) for value in session.high[start_index : end_index + 1])
    low = min(float(value) for value in session.low[start_index : end_index + 1])
    close = float(session.close[end_index])
    return (high - low) / close if close else 0.0


def safe_value(values: Any, index: int) -> float:
    try:
        value = float(values[index])
    except (TypeError, ValueError, IndexError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def event_key(row: dict[str, Any]) -> tuple[str, int, int]:
    return (str(row["session_date"]), int(row["signal_index"]), int(row["entry_index"]))


def bounded_index(index: int, length: int) -> int:
    return max(0, min(length - 1, index))


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def format_threshold(feature: str, value: float) -> str:
    if feature == "minute":
        return f"{int(value) // 60:02d}:{int(value) % 60:02d} ET"
    if feature.endswith("_pct") or feature in {"close_pos"}:
        return f"{value:.4%}"
    return f"{value:.4f}"


if __name__ == "__main__":
    raise SystemExit(main())
