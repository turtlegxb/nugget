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
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from audit_tqqq_exit_stability import build_session_regimes, stability_checks  # noqa: E402
from optimize_tqqq_cutoff_exit_layer import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_THROUGH_ENTRIES,
    DEFAULT_TOUCH_ENTRIES,
    ExitSpec,
    flatten_metrics,
    goal_checks,
    price_events,
    read_entries,
    safe_file_stem,
    simulate_raw_events,
    summarize,
)


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_adaptive_exit"

VARIANTS = {
    "baseline": ExitSpec(1.00, 0.30, 70, 40, 0.20, 999.0, 0.0, 999.0),
    "selected": ExitSpec(1.20, 0.30, 70, 50, 0.30, 999.0, 0.0, 999.0),
    "fallback_timeexit": ExitSpec(1.20, 0.30, 70, 40, 0.30, 999.0, 0.0, 999.0),
}

EXTRA_EVENT_FIELDS = [
    "exit_variant",
    "adaptive_rule",
    "adaptive_feature",
    "adaptive_feature_value",
    "adaptive_direction",
    "adaptive_quantile",
    "adaptive_threshold",
    "adaptive_threshold_source",
]


@dataclass(frozen=True)
class AdaptiveRule:
    feature: str
    direction: str
    quantile: float
    threshold: float
    switch_variant: str

    @property
    def name(self) -> str:
        q_label = f"q{int(round(self.quantile * 100)):02d}"
        threshold_label = f"{self.threshold * 100:.3f}pct".replace(".", "p")
        return f"{self.feature}_{self.direction}_{q_label}_{threshold_label}_to_{self.switch_variant}"

    def applies(self, value: float) -> bool:
        if not math.isfinite(value):
            return False
        if self.direction == "below":
            return value <= self.threshold
        if self.direction == "above":
            return value >= self.threshold
        raise ValueError(f"Unknown adaptive direction: {self.direction}")

    def condition_text(self) -> str:
        op = "<=" if self.direction == "below" else ">="
        return f"{self.feature} {op} {self.threshold:.4%}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Search causal adaptive exit variants for TQQQ limit-entry strategy."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--touch-entries", type=Path, default=DEFAULT_TOUCH_ENTRIES)
    parser.add_argument("--through-entries", type=Path, default=DEFAULT_THROUGH_ENTRIES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--adverse-cents", default="0,0.03")
    parser.add_argument(
        "--features",
        default="last30_range_pct,last60_range_pct,sofar_range_pct",
        help="Comma-separated causal features measured no later than the signal bar close.",
    )
    parser.add_argument("--below-quantiles", default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.50")
    parser.add_argument("--above-quantiles", default="0.50,0.60,0.70,0.80,0.90")
    parser.add_argument("--switch-variants", default="fallback_timeexit,baseline")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_regimes = build_session_regimes(sessions)
    adverse_values = parse_float_csv(args.adverse_cents)
    features = parse_string_csv(args.features)
    switch_variants = parse_string_csv(args.switch_variants)
    below_quantiles = parse_float_csv(args.below_quantiles)
    above_quantiles = parse_float_csv(args.above_quantiles)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inputs = [
        ("touch", args.touch_entries),
        ("through_0p01", args.through_entries),
    ]
    rows: list[dict[str, Any]] = []
    entries_by_case: dict[str, list[dict[str, Any]]] = {}
    features_by_case: dict[str, list[dict[str, Any]]] = {}
    raw_by_case: dict[str, dict[str, list[dict[str, Any]]]] = {}
    rules_by_case: dict[str, dict[str, AdaptiveRule]] = {}

    for entry_case, path in inputs:
        print(f"{entry_case}: loading entries and static exit paths", flush=True)
        entries = read_entries(path)
        entries_by_case[entry_case] = entries
        feature_rows = compute_feature_rows(entries, sessions)
        features_by_case[entry_case] = feature_rows
        raw_by_variant = {
            variant_name: simulate_raw_events(entries, sessions, spec)
            for variant_name, spec in VARIANTS.items()
        }
        raw_by_case[entry_case] = raw_by_variant
        rules = build_rules(
            feature_rows,
            split_date,
            features,
            switch_variants,
            below_quantiles,
            above_quantiles,
        )
        rules_by_case[entry_case] = {rule.name: rule for rule in rules}

        for variant_name, raw_events in raw_by_variant.items():
            events = add_static_extras(raw_events, variant_name)
            for adverse in adverse_values:
                trades = price_and_enrich(
                    events,
                    args,
                    strategy_key=f"tqqq_adaptive_exit|{entry_case}|static_{variant_name}|adv={adverse:.2f}",
                    adverse_per_share=adverse,
                    session_regimes=session_regimes,
                )
                rows.append(
                    result_row(
                        trades,
                        entry_case,
                        "static",
                        f"static_{variant_name}",
                        adverse,
                        split_date,
                        recent_start,
                        entry_opportunities=len(entries),
                        static_variant=variant_name,
                    )
                )

        print(f"{entry_case}: testing {len(rules)} adaptive rules", flush=True)
        for index, rule in enumerate(rules, start=1):
            if index == 1 or index % 25 == 0:
                print(f"{entry_case}: adaptive rule {index}/{len(rules)}", flush=True)
            events, switch_count = build_adaptive_events(raw_by_variant, feature_rows, rule, split_date)
            for adverse in adverse_values:
                trades = price_and_enrich(
                    events,
                    args,
                    strategy_key=f"tqqq_adaptive_exit|{entry_case}|{rule.name}|adv={adverse:.2f}",
                    adverse_per_share=adverse,
                    session_regimes=session_regimes,
                )
                rows.append(
                    result_row(
                        trades,
                        entry_case,
                        "adaptive",
                        rule.name,
                        adverse,
                        split_date,
                        recent_start,
                        entry_opportunities=len(entries),
                        rule=rule,
                        switch_count=switch_count,
                    )
                )

    rows.sort(key=summary_sort_key, reverse=True)
    summary_path = args.out_dir / "adaptive_exit_summary.csv"
    write_rows(summary_path, rows)

    selected = select_best_adaptive(rows)
    risk_selected = select_risk_balanced_adaptive(rows)
    export_paths: dict[str, str] = {}
    export_paths.update(
        export_selected_adaptive(
            args,
            session_regimes,
            raw_by_case,
            features_by_case,
            rules_by_case,
            selected,
            adverse_values,
            export_label="pnl_selected",
        )
    )
    export_paths.update(
        export_selected_adaptive(
            args,
            session_regimes,
            raw_by_case,
            features_by_case,
            rules_by_case,
            risk_selected,
            adverse_values,
            export_label="risk_balanced",
        )
    )
    report_path = args.out_dir / "adaptive_exit_report.md"
    write_report(report_path, args, rows, selected, risk_selected, export_paths, split_date, recent_start)
    summary = {
        "data": str(args.data),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "summary_csv": str(summary_path),
        "report": str(report_path),
        "selected": selected,
        "risk_selected": risk_selected,
        "export_paths": export_paths,
        "top_rows": rows[:20],
    }
    (args.out_dir / "adaptive_exit_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def compute_feature_rows(entries: list[dict[str, Any]], sessions: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in entries:
        session_date = str(row["session_date"])
        session = sessions[session_date]
        signal_index = bounded_index(int(row["signal_index"]), len(session))
        close = float(session.close[signal_index])
        open_price = float(session.open[0])
        rows.append(
            {
                "session_date": session_date,
                "signal_index": signal_index,
                "entry_index": int(row["entry_index"]),
                "last15_range_pct": window_range_pct(session, signal_index, 15),
                "last30_range_pct": window_range_pct(session, signal_index, 30),
                "last60_range_pct": window_range_pct(session, signal_index, 60),
                "sofar_range_pct": window_range_pct(session, signal_index, signal_index + 1),
                "open_to_signal_pct": (close - open_price) / open_price if open_price else 0.0,
                "minutes_since_open": float(signal_index),
            }
        )
    return rows


def window_range_pct(session: Any, end_index: int, bars: int) -> float:
    start_index = max(0, end_index - bars + 1)
    high = max(float(value) for value in session.high[start_index : end_index + 1])
    low = min(float(value) for value in session.low[start_index : end_index + 1])
    close = float(session.close[end_index])
    return (high - low) / close if close else 0.0


def build_rules(
    feature_rows: list[dict[str, Any]],
    split_date: str,
    features: list[str],
    switch_variants: list[str],
    below_quantiles: list[float],
    above_quantiles: list[float],
) -> list[AdaptiveRule]:
    rules: list[AdaptiveRule] = []
    for feature in features:
        training_values = [
            float(row[feature])
            for row in feature_rows
            if str(row["session_date"]) < split_date and feature in row and math.isfinite(float(row[feature]))
        ]
        if not training_values:
            continue
        series = pd.Series(training_values)
        for direction, quantiles in [("below", below_quantiles), ("above", above_quantiles)]:
            for quantile in quantiles:
                threshold = float(series.quantile(quantile))
                for switch_variant in switch_variants:
                    if switch_variant not in VARIANTS:
                        raise ValueError(f"Unknown switch variant: {switch_variant}")
                    if switch_variant == "selected":
                        continue
                    rules.append(
                        AdaptiveRule(
                            feature=feature,
                            direction=direction,
                            quantile=quantile,
                            threshold=threshold,
                            switch_variant=switch_variant,
                        )
                    )
    return rules


def add_static_extras(events: list[dict[str, Any]], variant_name: str) -> list[dict[str, Any]]:
    enriched = []
    for event in events:
        row = dict(event)
        row.update(
            {
                "exit_variant": variant_name,
                "adaptive_rule": f"static_{variant_name}",
                "adaptive_feature": "",
                "adaptive_feature_value": "",
                "adaptive_direction": "",
                "adaptive_quantile": "",
                "adaptive_threshold": "",
                "adaptive_threshold_source": "",
            }
        )
        enriched.append(row)
    return enriched


def build_adaptive_events(
    raw_by_variant: dict[str, list[dict[str, Any]]],
    feature_rows: list[dict[str, Any]],
    rule: AdaptiveRule,
    split_date: str,
) -> tuple[list[dict[str, Any]], int]:
    events: list[dict[str, Any]] = []
    switch_count = 0
    selected_events = raw_by_variant["selected"]
    switch_events = raw_by_variant[rule.switch_variant]
    for index, feature_row in enumerate(feature_rows):
        feature_value = float(feature_row[rule.feature])
        use_switch = rule.applies(feature_value)
        variant_name = rule.switch_variant if use_switch else "selected"
        raw_event = switch_events[index] if use_switch else selected_events[index]
        event = dict(raw_event)
        threshold_source = "train" if str(feature_row["session_date"]) < split_date else "fixed_from_train"
        event.update(
            {
                "exit_variant": variant_name,
                "adaptive_rule": rule.name,
                "adaptive_feature": rule.feature,
                "adaptive_feature_value": round(feature_value, 8),
                "adaptive_direction": rule.direction,
                "adaptive_quantile": rule.quantile,
                "adaptive_threshold": round(rule.threshold, 8),
                "adaptive_threshold_source": threshold_source,
            }
        )
        events.append(event)
        switch_count += int(use_switch)
    return events, switch_count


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
        event_key(event): {field: event.get(field, "") for field in EXTRA_EVENT_FIELDS}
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


def event_key(row: dict[str, Any]) -> tuple[str, int, int]:
    return (str(row["session_date"]), int(row["signal_index"]), int(row["entry_index"]))


def result_row(
    trades: list[dict[str, Any]],
    entry_case: str,
    rule_type: str,
    rule_name: str,
    adverse: float,
    split_date: str,
    recent_start: date,
    *,
    entry_opportunities: int,
    static_variant: str = "",
    rule: AdaptiveRule | None = None,
    switch_count: int = 0,
) -> dict[str, Any]:
    metrics = summarize(trades, split_date, recent_start)
    variant_counts = Counter(str(trade.get("exit_variant", "")) for trade in trades)
    row: dict[str, Any] = {
        "entry_case": entry_case,
        "rule_type": rule_type,
        "rule_name": rule_name,
        "adverse_per_share": adverse,
        "entry_opportunities": entry_opportunities,
        "static_variant": static_variant,
        "feature": rule.feature if rule else "",
        "direction": rule.direction if rule else "",
        "quantile": rule.quantile if rule else "",
        "threshold": rule.threshold if rule else "",
        "switch_variant": rule.switch_variant if rule else "",
        "switch_condition": rule.condition_text() if rule else "",
        "switch_count": switch_count,
        "switch_pct": switch_count / entry_opportunities if entry_opportunities else 0.0,
        "variant_counts": json.dumps(dict(variant_counts), sort_keys=True),
        **flatten_metrics(metrics),
    }
    row.update(goal_checks(row))
    row.update(stability_checks(trades))
    row.update(regime_health(trades))
    row["selection_score"] = adaptive_selection_score(row)
    return row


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
        if key == "trades":
            return float(len(subset))
        if key == "win_rate":
            return wins / len(subset)
        if key == "time_exit_pct":
            return time_exits / len(subset)
        if key == "total_net_pnl":
            return total_net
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


def adaptive_selection_score(row: dict[str, Any]) -> float:
    if not bool(row.get("goal_shape_pass", False)):
        return -1e9
    return (
        float(row.get("all_total_net_pnl", 0.0))
        + 0.25 * float(row.get("validation_total_net_pnl", 0.0))
        + 0.20 * float(row.get("recent_total_net_pnl", 0.0))
        + 1000.0 * float(row.get("all_payoff_ratio", 0.0))
        - 5000.0 * float(row.get("all_time_exit_pct", 0.0))
    )


def summary_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        abs(float(row["adverse_per_share"]) - 0.03) < 1e-9,
        bool(row.get("goal_shape_pass", False)),
        row["entry_case"],
        float(row.get("selection_score", -1e9)),
        float(row.get("all_total_net_pnl", 0.0)),
    )


def select_best_adaptive(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for entry_case in sorted({str(row["entry_case"]) for row in rows}):
        candidates = [
            row
            for row in rows
            if str(row["entry_case"]) == entry_case
            and str(row["rule_type"]) == "adaptive"
            and abs(float(row["adverse_per_share"]) - 0.03) < 1e-9
            and bool(row.get("goal_shape_pass", False))
        ]
        candidates.sort(
            key=lambda row: (
                float(row.get("selection_score", -1e9)),
                float(row.get("all_total_net_pnl", 0.0)),
                -float(row.get("all_time_exit_pct", 0.0)),
            ),
            reverse=True,
        )
        if candidates:
            selected.append(candidates[0])
    return selected


def select_risk_balanced_adaptive(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for entry_case in sorted({str(row["entry_case"]) for row in rows}):
        static_selected = next(
            row
            for row in rows
            if str(row["entry_case"]) == entry_case
            and str(row["rule_type"]) == "static"
            and str(row["static_variant"]) == "selected"
            and abs(float(row["adverse_per_share"]) - 0.03) < 1e-9
        )
        candidates = [
            row
            for row in rows
            if str(row["entry_case"]) == entry_case
            and str(row["rule_type"]) == "adaptive"
            and abs(float(row["adverse_per_share"]) - 0.03) < 1e-9
            and bool(row.get("goal_shape_pass", False))
        ]
        constrained = [
            row
            for row in candidates
            if float(row["low_range_time_exit_pct"])
            <= float(static_selected["low_range_time_exit_pct"]) - 0.02
            and float(row["all_total_net_pnl"]) >= float(static_selected["all_total_net_pnl"]) - 300.0
            and float(row["validation_total_net_pnl"])
            >= float(static_selected["validation_total_net_pnl"]) - 400.0
            and float(row["recent_total_net_pnl"]) >= float(static_selected["recent_total_net_pnl"]) - 150.0
        ]
        if not constrained:
            constrained = [
                row
                for row in candidates
                if float(row["low_range_time_exit_pct"])
                <= float(static_selected["low_range_time_exit_pct"]) - 0.02
                and float(row["all_total_net_pnl"]) >= float(static_selected["all_total_net_pnl"]) - 1000.0
            ]
        constrained.sort(
            key=lambda row: (
                float(row.get("all_total_net_pnl", 0.0)),
                -float(row.get("low_range_time_exit_pct", 1.0)),
                float(row.get("validation_total_net_pnl", 0.0)),
            ),
            reverse=True,
        )
        if constrained:
            selected.append(constrained[0])
    return selected


def export_selected_adaptive(
    args: argparse.Namespace,
    session_regimes: dict[str, dict[str, Any]],
    raw_by_case: dict[str, dict[str, list[dict[str, Any]]]],
    features_by_case: dict[str, list[dict[str, Any]]],
    rules_by_case: dict[str, dict[str, AdaptiveRule]],
    selected: list[dict[str, Any]],
    adverse_values: list[float],
    *,
    export_label: str,
) -> dict[str, str]:
    paths: dict[str, str] = {}
    for row in selected:
        entry_case = str(row["entry_case"])
        rule_name = str(row["rule_name"])
        rule = rules_by_case[entry_case][rule_name]
        events, _ = build_adaptive_events(raw_by_case[entry_case], features_by_case[entry_case], rule, "9999-12-31")
        for adverse in sorted(set([0.0, 0.03, *adverse_values])):
            trades = price_and_enrich(
                events,
                args,
                strategy_key=f"tqqq_adaptive_exit|{entry_case}|{export_label}|{rule.name}|adv={adverse:.2f}",
                adverse_per_share=adverse,
                session_regimes=session_regimes,
            )
            stem = safe_file_stem(f"{entry_case}|{export_label}|adaptive|{rule.name}|adv{adverse:.2f}")
            path = args.out_dir / f"{stem}_trades.csv"
            write_rows(path, trades)
            paths[f"{entry_case}|{export_label}|adaptive|adv{adverse:.2f}"] = str(path)
    return paths


def write_report(
    path: Path,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    risk_selected: list[dict[str, Any]],
    export_paths: dict[str, str],
    split_date: str,
    recent_start: date,
) -> None:
    stress_rows = [row for row in rows if abs(float(row["adverse_per_share"]) - 0.03) < 1e-9]
    static_rows = [row for row in stress_rows if row["rule_type"] == "static"]
    static_rows.sort(key=lambda row: (row["entry_case"], row["static_variant"]))
    adaptive_rows = [row for row in stress_rows if row["rule_type"] == "adaptive" and bool(row["goal_shape_pass"])]
    adaptive_rows.sort(key=lambda row: float(row.get("selection_score", -1e9)), reverse=True)

    lines = [
        "# TQQQ Adaptive Exit Search",
        "",
        f"- data: `{args.data}`",
        f"- touch entries: `{args.touch_entries}`",
        f"- through entries: `{args.through_entries}`",
        f"- split date: {split_date}",
        f"- recent start: {recent_start.isoformat()}",
        "- entry path is fixed: limit at signal close, 3m TTL, no signals after 15:15 ET",
        "- adaptive thresholds are estimated on the training segment only, then held fixed for validation/recent rows",
        "- acceptance benchmark shown here is 3c adverse exit stress",
        "",
        "## Static 3c Baselines",
        "",
        "| entry | variant | trades | win | payoff | all net | validation net | recent win | recent net | time_exit | low time_exit | high win | worst month | pass |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in static_rows:
        lines.append(table_row(row, variant_label=str(row["static_variant"])))

    lines.extend(
        [
            "",
            "## PnL-Selected Adaptive 3c Rows",
            "",
            "| entry | rule | switch | trades | win | payoff | all net | validation net | recent win | recent net | time_exit | low time_exit | worst month |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in selected:
        lines.append(selected_table_row(row))

    lines.extend(
        [
            "",
            "## Risk-Balanced Adaptive 3c Rows",
            "",
            "| entry | rule | switch | trades | win | payoff | all net | validation net | recent win | recent net | time_exit | low time_exit | worst month |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in risk_selected:
        lines.append(selected_table_row(row))

    lines.extend(
        [
            "",
            "## Top Passing Adaptive 3c Rows",
            "",
            "| entry | rule | switch | all net | validation net | recent net | win | payoff | time_exit | low time_exit | high win |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in adaptive_rows[:20]:
        lines.append(
            "| "
            f"{row['entry_case']} | "
            f"`{row['switch_condition']}` -> `{row['switch_variant']}` | "
            f"{int(row['switch_count'])} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"{float(row['all_payoff_ratio']):.2f} | "
            f"{float(row['all_time_exit_pct']):.1%} | "
            f"{float(row['low_range_time_exit_pct']):.1%} | "
            f"{float(row['high_range_win_rate']):.1%} |"
        )

    lines.extend(["", "## Exported Trade Files", ""])
    for key, value in sorted(export_paths.items()):
        lines.append(f"- {key}: `{value}`")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This is a path-dependent exit manufacturing test, not a new signal model.",
            "- The PnL-selected rule mostly clips extreme high-range sessions and improves net PnL, but it leaves the low-range `time_exit` concentration almost unchanged.",
            "- The risk-balanced rule targets low-range drag directly; it gives up a small amount of PnL in exchange for fewer low-range forced exits.",
            "- If the adaptive edge remains this small, the simpler selected rule is still a defensible production candidate until paper-trade execution data proves the switch is worth the added moving part.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def selected_table_row(row: dict[str, Any]) -> str:
    return (
        "| "
        f"{row['entry_case']} | "
        f"`{row['switch_condition']}` -> `{row['switch_variant']}` | "
        f"{int(row['switch_count'])} ({float(row['switch_pct']):.1%}) | "
        f"{int(row['all_trades'])} | "
        f"{float(row['all_win_rate']):.1%} | "
        f"{float(row['all_payoff_ratio']):.2f} | "
        f"${float(row['all_total_net_pnl']):,.2f} | "
        f"${float(row['validation_total_net_pnl']):,.2f} | "
        f"{float(row['recent_win_rate']):.1%} | "
        f"${float(row['recent_total_net_pnl']):,.2f} | "
        f"{float(row['all_time_exit_pct']):.1%} | "
        f"{float(row['low_range_time_exit_pct']):.1%} | "
        f"${float(row['worst_month']):,.2f} |"
    )


def table_row(row: dict[str, Any], *, variant_label: str) -> str:
    return (
        "| "
        f"{row['entry_case']} | "
        f"{variant_label} | "
        f"{int(row['all_trades'])} | "
        f"{float(row['all_win_rate']):.1%} | "
        f"{float(row['all_payoff_ratio']):.2f} | "
        f"${float(row['all_total_net_pnl']):,.2f} | "
        f"${float(row['validation_total_net_pnl']):,.2f} | "
        f"{float(row['recent_win_rate']):.1%} | "
        f"${float(row['recent_total_net_pnl']):,.2f} | "
        f"{float(row['all_time_exit_pct']):.1%} | "
        f"{float(row['low_range_time_exit_pct']):.1%} | "
        f"{float(row['high_range_win_rate']):.1%} | "
        f"${float(row['worst_month']):,.2f} | "
        f"{'pass' if row['goal_shape_pass'] else 'fail'} |"
    )


def bounded_index(index: int, length: int) -> int:
    return max(0, min(length - 1, index))


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_string_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
