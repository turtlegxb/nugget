from __future__ import annotations

import argparse
import json
import math
import sys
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

from audit_tqqq_failed_or_long_open_trigger import build_orders  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_extended_open_triggers import (  # noqa: E402
    build_context_flags,
    build_signal_specs,
    load_extended_features,
    precompute_signals,
)
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    parse_float_csv,
    replay_orders,
    safe_name,
    summarize_scopes,
)


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_failed_or_long_targeted_scan_20260627_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Targeted causal rescan for the TQQQ failed-opening-range long trigger family."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--opening-minutes", default="30")
    parser.add_argument("--break-buffers", default="0,0.03")
    parser.add_argument("--close-positions", default="0.55,0.65")
    parser.add_argument("--context-features", default="tqqq_path_prior_after_range_pct,tqqq_path_prior_after_max_runup_pct,qqq_path_prior_after_range_pct,qqq_path_prior_after_max_runup_pct")
    parser.add_argument("--context-quantiles", default="0.60,0.65,0.70,0.75")
    parser.add_argument("--targets", default="0.40,0.45,0.50,0.55")
    parser.add_argument("--stops", default="0.55,0.60,0.70,0.75")
    parser.add_argument("--max-holds", default="15,20,25")
    parser.add_argument("--patient-offset-cents", default="3")
    parser.add_argument("--fill-through-cents", default="3,5")
    parser.add_argument("--exit-adverse-cents", default="3")
    parser.add_argument("--participation-scenarios", default="full,part010")
    parser.add_argument("--entry-timeout-bars", type=int, default=3)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--max-validation-dd-multiple", type=float, default=2.0)
    parser.add_argument("--reference-dd", type=float, default=366.9568)
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    parser.add_argument("--write-top-trade-files", type=int, default=12)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extended = load_extended_features(args.extended_features)
    signal_specs = build_target_signal_specs(args)
    signals_by_spec = precompute_signals(sessions, signal_specs)
    context_specs = build_target_context_specs(extended, args)
    context_flags, context_audit = build_context_flags(
        extended,
        context_specs,
        session_dates,
        min_history=int(args.context_min_history),
        window=int(args.context_window),
    )
    write_rows(args.out_dir / "failed_or_long_targeted_context_audit.csv", context_audit)

    scenarios = build_scenarios(args)
    rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    trade_sets: dict[str, list[dict[str, Any]]] = {}
    total_candidates = (
        len(signal_specs)
        * len(context_specs)
        * len(parse_float_csv(args.targets))
        * len(parse_float_csv(args.stops))
        * len(parse_int_csv(args.max_holds))
        * len(parse_float_csv(args.patient_offset_cents))
    )
    count = 0
    for signal_spec in signal_specs:
        signals = signals_by_spec[str(signal_spec["name"])]
        for context_spec in context_specs:
            gated_signals = [
                signal for signal in signals if context_flags[str(context_spec["name"])].get(str(signal["session_date"]), False)
            ]
            if not gated_signals:
                continue
            for target in parse_float_csv(args.targets):
                for stop in parse_float_csv(args.stops):
                    for max_hold in parse_int_csv(args.max_holds):
                        for offset in parse_float_csv(args.patient_offset_cents):
                            count += 1
                            if count == 1 or count % 250 == 0:
                                print(f"candidate {count}/{total_candidates}", flush=True)
                            orders_args = order_args(args, target, stop, max_hold, offset)
                            orders = build_orders(gated_signals, orders_args, signal_spec, context_spec)
                            candidate_key = candidate_name(signal_spec, context_spec, target, stop, max_hold, offset)
                            scenario_rows: list[dict[str, Any]] = []
                            for scenario_label, scenario in scenarios:
                                trades, audit = replay_orders(orders, sessions, orders_args, scenario)
                                metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
                                row = {
                                    "candidate_key": candidate_key,
                                    "scenario_label": scenario_label,
                                    "scenario_key": scenario.key,
                                    "signal_name": signal_spec["name"],
                                    "context_name": context_spec["name"],
                                    "context_feature": context_spec.get("feature", ""),
                                    "context_direction": context_spec.get("direction", ""),
                                    "context_quantile": context_spec.get("quantile", ""),
                                    "target_per_share": target,
                                    "stop_per_share": stop,
                                    "max_hold_minutes": max_hold,
                                    "patient_offset_cents": offset,
                                    "fill_through_cents": scenario.fill_through_cents,
                                    "entry_participation_pct": scenario.entry_participation_pct,
                                    "min_fill_fraction": scenario.min_fill_fraction,
                                    "exit_adverse_cents": scenario.exit_adverse_cents,
                                    "raw_signals": len(signals),
                                    "gated_signals": len(gated_signals),
                                    "orders": len(orders),
                                    **audit,
                                    **flatten_metrics(metrics),
                                }
                                row.update(strict_flags(row, args))
                                rows.append(row)
                                scenario_rows.append(row)
                                key = f"{candidate_key}|{scenario_label}|{scenario.key}"
                                if should_keep_trades(row, args):
                                    trade_sets[key] = trades
                            paired_rows.extend(pair_candidate_rows(scenario_rows, args))

    rows.sort(key=sort_row, reverse=True)
    paired_rows.sort(key=sort_paired, reverse=True)
    summary_csv = args.out_dir / "failed_or_long_targeted_summary.csv"
    paired_csv = args.out_dir / "failed_or_long_targeted_paired.csv"
    summary_json = args.out_dir / "failed_or_long_targeted_summary.json"
    report_path = args.out_dir / "failed_or_long_targeted_report.md"
    write_rows(summary_csv, rows)
    write_rows(paired_csv, paired_rows)

    trade_files: dict[str, str] = {}
    for row in paired_rows[: max(0, int(args.write_top_trade_files))]:
        key_prefix = str(row["candidate_key"])
        for scenario_key, trades in list(trade_sets.items()):
            if not scenario_key.startswith(key_prefix + "|full|fill3c"):
                continue
            path = args.out_dir / f"{safe_name(scenario_key)}_trades.csv"
            write_rows(path, trades)
            trade_files[scenario_key] = str(path)

    summary = {
        "data": str(args.data),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "signal_specs": len(signal_specs),
        "context_specs": len(context_specs),
        "candidates": total_candidates,
        "rows": len(rows),
        "paired_rows": len(paired_rows),
        "strict_paired_passes": sum(1 for row in paired_rows if row["strict_paired_pass"]),
        "manufacturing_5c_passes": sum(1 for row in paired_rows if row["five_c_paired_pass"]),
        "audit": {
            "uses_existing_signal_family_without_retraining": True,
            "context_thresholds_use_prior_sessions_only": True,
            "prior_after_features_shifted_to_next_decision_day": True,
            "limit_order_starts_at_signal_index_plus_one": True,
            "full_and_part010_paired": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "gates": {
            "target_win_rate": args.target_win_rate,
            "min_validation_trades": args.min_validation_trades,
            "max_validation_drawdown": -abs(args.reference_dd) * float(args.max_validation_dd_multiple),
        },
        "top_paired_rows": paired_rows[:40],
        "trade_files": trade_files,
        "outputs": {
            "summary_csv": str(summary_csv),
            "paired_csv": str(paired_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_target_signal_specs(args: argparse.Namespace) -> list[dict[str, Any]]:
    wanted_names = set()
    for opening in parse_int_csv(args.opening_minutes):
        for buf in parse_float_csv(args.break_buffers):
            for cp in parse_float_csv(args.close_positions):
                wanted_names.add(f"failed_or_long_or{opening}_buf{buf:g}_cp{cp:g}")
    return [spec for spec in build_signal_specs() if str(spec["name"]) in wanted_names]


def build_target_context_specs(extended: pd.DataFrame, args: argparse.Namespace) -> list[dict[str, Any]]:
    columns = set(extended.columns)
    specs: list[dict[str, Any]] = []
    for feature in [item.strip() for item in str(args.context_features).split(",") if item.strip()]:
        if feature not in columns:
            continue
        for quantile in parse_float_csv(args.context_quantiles):
            specs.append(
                {
                    "name": f"{feature}_high_pastq{quantile:.2f}",
                    "feature": feature,
                    "direction": "high",
                    "quantile": quantile,
                }
            )
    return specs


def build_scenarios(args: argparse.Namespace) -> list[tuple[str, FillScenario]]:
    selected = {item.strip().lower() for item in str(args.participation_scenarios).split(",") if item.strip()}
    scenarios: list[tuple[str, FillScenario]] = []
    for fill in parse_float_csv(args.fill_through_cents):
        for exit_adv in parse_float_csv(args.exit_adverse_cents):
            if "full" in selected:
                scenarios.append(("full", FillScenario(fill, 100.0, 1.0, exit_adv)))
            if "part010" in selected:
                scenarios.append(("part010", FillScenario(fill, 0.10, 0.25, exit_adv)))
    return scenarios


def order_args(args: argparse.Namespace, target: float, stop: float, max_hold: int, offset: float) -> argparse.Namespace:
    copied = argparse.Namespace(**vars(args))
    copied.target = target
    copied.stop = stop
    copied.max_hold = max_hold
    copied.patient_offset_cents = offset
    return copied


def candidate_name(
    signal_spec: dict[str, Any],
    context_spec: dict[str, Any],
    target: float,
    stop: float,
    max_hold: int,
    offset: float,
) -> str:
    return "|".join(
        [
            str(signal_spec["name"]),
            str(context_spec["name"]),
            f"t{target:g}",
            f"s{stop:g}",
            f"h{max_hold:g}",
            f"po{offset:g}c",
        ]
    )


def strict_flags(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    max_validation_dd = -abs(float(args.reference_dd)) * float(args.max_validation_dd_multiple)
    pass_basic = (
        int(row.get("validation_trades", 0)) >= int(args.min_validation_trades)
        and float(row.get("validation_win_rate", 0.0)) >= float(args.target_win_rate)
        and float(row.get("validation_total_net_pnl", 0.0)) > 0.0
        and float(row.get("recent_total_net_pnl", 0.0)) > 0.0
    )
    return {
        "all_win_pass": float(row.get("all_win_rate", 0.0)) >= float(args.target_win_rate),
        "validation_dd_pass": float(row.get("validation_max_drawdown", 0.0)) >= max_validation_dd,
        "manufacturing_pass": pass_basic,
        "strict_pass": (
            pass_basic
            and float(row.get("all_win_rate", 0.0)) >= float(args.target_win_rate)
            and float(row.get("validation_max_drawdown", 0.0)) >= max_validation_dd
        ),
    }


def pair_candidate_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    by_stress: dict[tuple[float, float], dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_stress.setdefault((float(row["fill_through_cents"]), float(row["exit_adverse_cents"])), {})[
            str(row["scenario_label"])
        ] = row
    paired: list[dict[str, Any]] = []
    for (fill, exit_adv), scenarios in by_stress.items():
        full = scenarios.get("full")
        part = scenarios.get("part010")
        if not full or not part:
            continue
        min_net = min(float(full["validation_total_net_pnl"]), float(part["validation_total_net_pnl"]))
        min_recent = min(float(full["recent_total_net_pnl"]), float(part["recent_total_net_pnl"]))
        min_trades = min(int(full["validation_trades"]), int(part["validation_trades"]))
        min_win = min(float(full["validation_win_rate"]), float(part["validation_win_rate"]))
        min_all_win = min(float(full["all_win_rate"]), float(part["all_win_rate"]))
        worst_dd = min(float(full["validation_max_drawdown"]), float(part["validation_max_drawdown"]))
        max_validation_dd = -abs(float(args.reference_dd)) * float(args.max_validation_dd_multiple)
        paired.append(
            {
                "candidate_key": full["candidate_key"],
                "signal_name": full["signal_name"],
                "context_name": full["context_name"],
                "context_feature": full["context_feature"],
                "context_quantile": full["context_quantile"],
                "target_per_share": full["target_per_share"],
                "stop_per_share": full["stop_per_share"],
                "max_hold_minutes": full["max_hold_minutes"],
                "patient_offset_cents": full["patient_offset_cents"],
                "fill_through_cents": fill,
                "exit_adverse_cents": exit_adv,
                "min_all_win_rate": min_all_win,
                "min_validation_trades": min_trades,
                "min_validation_win_rate": min_win,
                "min_validation_net_pnl": min_net,
                "worst_validation_drawdown": worst_dd,
                "min_recent_net_pnl": min_recent,
                "both_manufacturing_pass": bool(full["manufacturing_pass"]) and bool(part["manufacturing_pass"]),
                "strict_paired_pass": (
                    bool(full["strict_pass"])
                    and bool(part["strict_pass"])
                    and fill == 3.0
                    and exit_adv == 3.0
                ),
                "five_c_paired_pass": (
                    bool(full["strict_pass"])
                    and bool(part["strict_pass"])
                    and fill == 5.0
                    and exit_adv == 3.0
                ),
                "drawdown_gate": max_validation_dd,
                "paired_score": paired_score(min_net, min_recent, worst_dd, min_trades, min_all_win),
            }
        )
    return paired


def paired_score(min_net: float, min_recent: float, worst_dd: float, min_trades: int, min_all_win: float) -> float:
    sample_penalty = max(0, 50 - int(min_trades)) * 50.0
    all_win_penalty = max(0.0, 0.60 - float(min_all_win)) * 2000.0
    return round((float(min_net) + 0.5 * float(min_recent) - sample_penalty - all_win_penalty) / max(abs(float(worst_dd)), 1.0), 6)


def should_keep_trades(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        str(row["scenario_label"]) == "full"
        and float(row["fill_through_cents"]) == 3.0
        and float(row["exit_adverse_cents"]) == 3.0
        and (bool(row.get("strict_pass", False)) or bool(row.get("manufacturing_pass", False)))
    )


def sort_row(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("strict_pass", False)),
        bool(row.get("manufacturing_pass", False)),
        float(row.get("all_win_rate", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        -abs(float(row.get("validation_max_drawdown", 0.0))),
    )


def sort_paired(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("strict_paired_pass", False)),
        bool(row.get("five_c_paired_pass", False)),
        float(row.get("paired_score", 0.0)),
        float(row.get("min_validation_net_pnl", 0.0)),
        -abs(float(row.get("worst_validation_drawdown", 0.0))),
    )


def parse_int_csv(value: str) -> list[int]:
    return [int(float(item.strip())) for item in str(value).split(",") if item.strip()]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Failed-Opening-Range Targeted Scan",
        "",
        "## Summary",
        "",
        f"- candidates: {summary['candidates']}; paired rows: {summary['paired_rows']}",
        f"- strict 3c/3c paired passes: {summary['strict_paired_passes']}",
        f"- 5c/3c paired passes: {summary['manufacturing_5c_passes']}",
        f"- validation drawdown gate: ${summary['gates']['max_validation_drawdown']:,.2f}",
        "",
        "## Top Paired Rows",
        "",
        "| strict | 5c pass | fill | context | t/s/h | all win | val trades | val win | val net | val DD | recent | score |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["top_paired_rows"][:30]:
        lines.append(
            f"| {bool(row['strict_paired_pass'])} | {bool(row['five_c_paired_pass'])} | "
            f"{float(row['fill_through_cents']):.0f}c | `{row['context_name']}` | "
            f"{float(row['target_per_share']):.2f}/{float(row['stop_per_share']):.2f}/{int(row['max_hold_minutes'])} | "
            f"{float(row['min_all_win_rate']):.1%} | {int(row['min_validation_trades'])} | "
            f"{float(row['min_validation_win_rate']):.1%} | ${float(row['min_validation_net_pnl']):,.2f} | "
            f"${float(row['worst_validation_drawdown']):,.2f} | ${float(row['min_recent_net_pnl']):,.2f} | "
            f"{float(row['paired_score']):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- uses existing signal family without retraining: `{summary['audit']['uses_existing_signal_family_without_retraining']}`",
            f"- context thresholds use prior sessions only: `{summary['audit']['context_thresholds_use_prior_sessions_only']}`",
            f"- full and part010 paired: `{summary['audit']['full_and_part010_paired']}`",
            f"- no future function added: `{summary['audit']['no_future_function_added']}`",
            "",
            "## Outputs",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- paired CSV: `{summary['outputs']['paired_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
