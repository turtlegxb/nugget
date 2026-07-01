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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_extended_open_context_deployment_gates import (  # noqa: E402
    build_gate_specs,
    load_extended_feature_frame,
)
from scan_tqqq_extended_open_triggers import build_context_flags  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    replay_orders,
    safe_name,
    summarize_scopes,
)


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_limit_regime_expanded_long_scan_payoff035_polygon_refresh_20260627_v1"
    / "tqqq_limit_regime_orders.csv"
)
DEFAULT_CANDIDATES = (
    ROOT_DIR
    / "data/research/tqqq_limit_regime_expanded_long_scan_payoff035_polygon_refresh_20260627_v1"
    / "tqqq_limit_regime_candidates.csv"
)
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_expanded_long_extended_gate_scan_20260627_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply causal extended-time gates to promising expanded-long TQQQ limit-entry candidates."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--gate-mode", choices=("curated", "broad"), default="curated")
    parser.add_argument(
        "--gate-features",
        default="",
        help="Optional comma-separated extended feature list. When set, overrides --gate-mode feature discovery.",
    )
    parser.add_argument("--gate-quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--gate-directions", default="high,low")
    parser.add_argument("--top-candidates", type=int, default=20)
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", default="3,5")
    parser.add_argument("--exit-adverse-cents", type=float, default=3.0)
    parser.add_argument("--participation-scenarios", default="full,part010")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--max-validation-dd-multiple", type=float, default=2.0)
    parser.add_argument("--reference-dd", type=float, default=366.9568)
    parser.add_argument("--write-top-trade-files", type=int, default=12)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders, parse_dates=["signal_time"])
    orders["session_date"] = orders["session_date"].astype(str)
    candidates = pd.read_csv(args.candidates)
    selected_candidates = select_candidates(candidates, args.top_candidates)
    selected_candidates.to_csv(args.out_dir / "selected_near_miss_candidates.csv", index=False)

    feature_frame = load_extended_feature_frame(args.extended_features, session_dates)
    gate_specs = build_selected_gate_specs(feature_frame, args)
    flags, context_audit = build_context_flags(
        feature_frame,
        gate_specs,
        session_dates,
        min_history=int(args.context_min_history),
        window=int(args.context_window),
    )
    write_rows(args.out_dir / "expanded_long_extended_gate_context_audit.csv", context_audit)

    scenarios = build_scenarios(args)
    rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    trade_sets: dict[str, list[dict[str, Any]]] = {}

    all_gate_specs = [
        {
            "name": "no_extra_extended_gate",
            "feature": "none",
            "direction": "none",
            "quantile": math.nan,
            "pass_by_date": {session_date: True for session_date in session_dates},
        }
    ]
    for spec in gate_specs:
        all_gate_specs.append({**spec, "pass_by_date": flags[str(spec["name"])]})

    total = max(1, len(selected_candidates) * len(all_gate_specs))
    completed = 0
    for candidate in selected_candidates.to_dict("records"):
        base_orders = reconstruct_orders(orders, candidate)
        if base_orders.empty:
            continue
        for gate in all_gate_specs:
            completed += 1
            if completed == 1 or completed % 250 == 0:
                print(f"expanded-long extended gate {completed}/{total}", flush=True)
            allowed_dates = {session_date for session_date, passed in gate["pass_by_date"].items() if passed}
            gated_orders = base_orders[base_orders["session_date"].isin(allowed_dates)].copy()
            scenario_rows: list[dict[str, Any]] = []
            for scenario_label, scenario in scenarios:
                trades, audit = replay_orders(gated_orders, sessions, args, scenario)
                metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
                row = {
                    "candidate_key": str(candidate["strategy_key"]),
                    "base_key": str(candidate["base_key"]),
                    "motif": str(candidate["motif"]),
                    "side": str(candidate["side"]),
                    "variant": str(candidate["variant"]),
                    "window_name": str(candidate["window_name"]),
                    "filter_key": str(candidate["filter_key"]),
                    "target_per_share": float(candidate["target_per_share"]),
                    "stop_per_share": float(candidate["stop_per_share"]),
                    "max_hold_minutes": int(candidate["max_hold_minutes"]),
                    "scenario_label": scenario_label,
                    "scenario_key": scenario.key,
                    "fill_through_cents": scenario.fill_through_cents,
                    "entry_participation_pct": scenario.entry_participation_pct,
                    "min_fill_fraction": scenario.min_fill_fraction,
                    "exit_adverse_cents": scenario.exit_adverse_cents,
                    "gate_name": gate["name"],
                    "gate_feature": gate["feature"],
                    "gate_direction": gate["direction"],
                    "gate_quantile": gate["quantile"],
                    "source_orders": int(len(base_orders)),
                    "gated_orders": int(len(gated_orders)),
                    **audit,
                    **flatten_metrics(metrics),
                }
                row.update(strict_flags(row, args))
                rows.append(row)
                scenario_rows.append(row)
                if should_keep_trades(row, args):
                    key = row_key(row)
                    trade_sets[key] = trades
            paired_rows.extend(pair_rows(scenario_rows, args))

    rows.sort(key=sort_row, reverse=True)
    paired_rows.sort(key=sort_paired, reverse=True)
    summary_csv = args.out_dir / "expanded_long_extended_gate_summary.csv"
    paired_csv = args.out_dir / "expanded_long_extended_gate_paired.csv"
    summary_json = args.out_dir / "expanded_long_extended_gate_summary.json"
    report_path = args.out_dir / "expanded_long_extended_gate_report.md"
    write_rows(summary_csv, rows)
    write_rows(paired_csv, paired_rows)

    trade_files: dict[str, str] = {}
    for paired in paired_rows[: max(0, int(args.write_top_trade_files))]:
        prefix = f"{paired['candidate_key']}|{paired['gate_name']}"
        for key, trades in list(trade_sets.items()):
            if not key.startswith(prefix):
                continue
            path = args.out_dir / f"{safe_name(key)}_trades.csv"
            write_rows(path, trades)
            trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "candidates": str(args.candidates),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "gate_mode": args.gate_mode,
        "selected_candidates": len(selected_candidates),
        "gate_specs": len(gate_specs),
        "rows": len(rows),
        "paired_rows": len(paired_rows),
        "strict_3c_paired_passes": sum(1 for row in paired_rows if row["strict_3c_paired_pass"]),
        "five_c_paired_passes": sum(1 for row in paired_rows if row["five_c_paired_pass"]),
        "top_paired_rows": paired_rows[:40],
        "top_rows": rows[:40],
        "trade_files": trade_files,
        "audit": {
            "source_candidates_from_expanded_long_scan": True,
            "extended_thresholds_use_prior_sessions_only": True,
            "prior_after_features_shifted_to_next_decision_day": True,
            "premarket_features_known_by_0929_et": True,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "full_and_part010_paired": True,
            "three_c_and_five_c_fill_through_tested": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "gates": {
            "target_win_rate": args.target_win_rate,
            "min_validation_trades": args.min_validation_trades,
            "max_validation_drawdown": -abs(args.reference_dd) * float(args.max_validation_dd_multiple),
        },
        "outputs": {
            "selected_candidates": str(args.out_dir / "selected_near_miss_candidates.csv"),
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


def select_candidates(candidates: pd.DataFrame, top_n: int) -> pd.DataFrame:
    frame = candidates.copy()
    numeric_cols = [
        "all_trades",
        "all_win_rate",
        "all_total_net_pnl",
        "all_max_drawdown",
        "validation_trades",
        "validation_win_rate",
        "validation_total_net_pnl",
        "validation_max_drawdown",
        "recent_trades",
        "recent_win_rate",
        "recent_total_net_pnl",
    ]
    for column in numeric_cols:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    enough_validation = frame["validation_trades"] >= 50
    promising = enough_validation & (
        (frame["validation_win_rate"] >= 0.60)
        | (frame["validation_total_net_pnl"] > 0)
        | (frame["recent_total_net_pnl"] > 0)
    )
    frame = frame[promising].copy()
    if frame.empty:
        frame = candidates.head(top_n).copy()
    frame["selection_score"] = (
        frame["validation_total_net_pnl"].fillna(0.0) / (frame["validation_max_drawdown"].abs().fillna(0.0) + 1.0)
        + 0.80 * frame["recent_total_net_pnl"].fillna(0.0) / (frame["validation_max_drawdown"].abs().fillna(0.0) + 1.0)
        + 1.50 * (frame["validation_win_rate"].fillna(0.0) - 0.60)
        + 0.75 * (frame["all_win_rate"].fillna(0.0) - 0.58)
        + 0.20 * (frame["all_total_net_pnl"].fillna(0.0) > 0).astype(float)
    )
    frame = frame.sort_values(
        ["selection_score", "validation_total_net_pnl", "recent_total_net_pnl", "all_win_rate"],
        ascending=False,
    )
    return frame.head(max(1, int(top_n))).reset_index(drop=True)


def reconstruct_orders(orders: pd.DataFrame, candidate: dict[str, Any]) -> pd.DataFrame:
    selected = orders[
        (orders["base_key"].astype(str) == str(candidate["base_key"]))
        & (pd.to_numeric(orders["minute"], errors="coerce") >= int(candidate["entry_start_minute"]))
        & (pd.to_numeric(orders["minute"], errors="coerce") < int(candidate["entry_cutoff_minute"]))
    ].copy()
    filter_op = str(candidate.get("filter_op", "all"))
    filter_feature = str(candidate.get("filter_feature", "all"))
    if filter_op != "all" and filter_feature in selected.columns:
        threshold = float(candidate["filter_threshold"])
        values = pd.to_numeric(selected[filter_feature], errors="coerce")
        if filter_op == ">=":
            selected = selected[values >= threshold].copy()
        elif filter_op == "<=":
            selected = selected[values <= threshold].copy()
        else:
            raise ValueError(f"Unknown filter op: {filter_op}")
    selected["wf_target_per_share"] = float(candidate["target_per_share"])
    selected["wf_stop_per_share"] = float(candidate["stop_per_share"])
    selected["wf_max_hold_minutes"] = int(candidate["max_hold_minutes"])
    selected["wf_failure_exit_minutes"] = 0
    selected["wf_failure_min_favorable"] = 0.0
    selected["wf_lock_trigger"] = 0.0
    selected["wf_lock_profit"] = 0.0
    selected["wf_trail_start"] = 0.0
    selected["wf_trail_distance"] = 0.0
    selected["wf_position_scale"] = 1.0
    keep_columns = [
        "session_date",
        "signal_index",
        "signal_time",
        "motif",
        "side",
        "variant",
        "base_key",
        "limit_price",
        "entry_timeout_bars",
        "wf_target_per_share",
        "wf_stop_per_share",
        "wf_max_hold_minutes",
        "wf_failure_exit_minutes",
        "wf_failure_min_favorable",
        "wf_lock_trigger",
        "wf_lock_profit",
        "wf_trail_start",
        "wf_trail_distance",
        "wf_position_scale",
    ]
    return (
        selected[[column for column in keep_columns if column in selected.columns]]
        .sort_values(["session_date", "signal_index", "limit_price"])
        .reset_index(drop=True)
    )


def build_selected_gate_specs(features: pd.DataFrame, args: argparse.Namespace) -> list[dict[str, Any]]:
    explicit_features = [item.strip() for item in str(args.gate_features).split(",") if item.strip()]
    if not explicit_features:
        return build_gate_specs(features, args.gate_mode)
    available = set(features.columns)
    directions = [item.strip() for item in str(args.gate_directions).split(",") if item.strip()]
    quantiles = parse_float_csv(args.gate_quantiles)
    specs: list[dict[str, Any]] = []
    for feature in explicit_features:
        if feature not in available or not pd.api.types.is_numeric_dtype(features[feature]):
            continue
        for direction in directions:
            if direction not in {"high", "low"}:
                continue
            for quantile in quantiles:
                specs.append(
                    {
                        "name": f"{feature}_{direction}_pastq{quantile:.2f}",
                        "feature": feature,
                        "direction": direction,
                        "quantile": quantile,
                    }
                )
    return specs


def build_scenarios(args: argparse.Namespace) -> list[tuple[str, FillScenario]]:
    selected = {item.strip().lower() for item in str(args.participation_scenarios).split(",") if item.strip()}
    scenarios: list[tuple[str, FillScenario]] = []
    for fill in parse_float_csv(args.fill_through_cents):
        if "full" in selected:
            scenarios.append(
                (
                    f"full_fill{fill:g}c",
                    FillScenario(
                        fill_through_cents=fill,
                        entry_participation_pct=100.0,
                        min_fill_fraction=1.0,
                        exit_adverse_cents=float(args.exit_adverse_cents),
                    ),
                )
            )
        if "part010" in selected:
            scenarios.append(
                (
                    f"part010_fill{fill:g}c",
                    FillScenario(
                        fill_through_cents=fill,
                        entry_participation_pct=0.10,
                        min_fill_fraction=0.25,
                        exit_adverse_cents=float(args.exit_adverse_cents),
                    ),
                )
            )
    if not scenarios:
        raise ValueError("No scenarios selected")
    return scenarios


def strict_flags(row: dict[str, Any], args: argparse.Namespace) -> dict[str, bool]:
    max_validation_dd = -abs(float(args.reference_dd)) * float(args.max_validation_dd_multiple)
    flags = {
        "pass_all_win": float(row["all_win_rate"]) >= float(args.target_win_rate),
        "pass_all_pnl": float(row["all_total_net_pnl"]) > 0.0,
        "pass_validation_trades": int(row["validation_trades"]) >= int(args.min_validation_trades),
        "pass_validation_win": float(row["validation_win_rate"]) >= float(args.target_win_rate),
        "pass_validation_pnl": float(row["validation_total_net_pnl"]) > 0.0,
        "pass_validation_drawdown": float(row["validation_max_drawdown"]) >= max_validation_dd,
        "pass_recent_pnl": float(row["recent_total_net_pnl"]) > 0.0,
    }
    flags["strict_pass"] = all(flags.values())
    return flags


def pair_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, float], dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault((str(row["gate_name"]), float(row["fill_through_cents"])), {})[
            str(row["scenario_label"])
        ] = row
    paired: list[dict[str, Any]] = []
    for (gate_name, fill), scenarios in by_key.items():
        full = scenarios.get(f"full_fill{fill:g}c")
        part = scenarios.get(f"part010_fill{fill:g}c")
        if not full or not part:
            continue
        row = {
            "candidate_key": full["candidate_key"],
            "base_key": full["base_key"],
            "motif": full["motif"],
            "side": full["side"],
            "variant": full["variant"],
            "window_name": full["window_name"],
            "filter_key": full["filter_key"],
            "target_per_share": full["target_per_share"],
            "stop_per_share": full["stop_per_share"],
            "max_hold_minutes": full["max_hold_minutes"],
            "gate_name": gate_name,
            "gate_feature": full["gate_feature"],
            "gate_direction": full["gate_direction"],
            "gate_quantile": full["gate_quantile"],
            "fill_through_cents": fill,
            "full_trades": int(full["all_trades"]),
            "full_all_win_rate": float(full["all_win_rate"]),
            "full_all_net_pnl": float(full["all_total_net_pnl"]),
            "full_validation_trades": int(full["validation_trades"]),
            "full_validation_win_rate": float(full["validation_win_rate"]),
            "full_validation_net_pnl": float(full["validation_total_net_pnl"]),
            "full_validation_max_drawdown": float(full["validation_max_drawdown"]),
            "full_recent_net_pnl": float(full["recent_total_net_pnl"]),
            "full_strict_pass": bool(full["strict_pass"]),
            "part010_trades": int(part["all_trades"]),
            "part010_all_win_rate": float(part["all_win_rate"]),
            "part010_all_net_pnl": float(part["all_total_net_pnl"]),
            "part010_validation_trades": int(part["validation_trades"]),
            "part010_validation_win_rate": float(part["validation_win_rate"]),
            "part010_validation_net_pnl": float(part["validation_total_net_pnl"]),
            "part010_validation_max_drawdown": float(part["validation_max_drawdown"]),
            "part010_recent_net_pnl": float(part["recent_total_net_pnl"]),
            "part010_strict_pass": bool(part["strict_pass"]),
        }
        row["min_all_win_rate"] = min(row["full_all_win_rate"], row["part010_all_win_rate"])
        row["min_all_net_pnl"] = min(row["full_all_net_pnl"], row["part010_all_net_pnl"])
        row["min_validation_trades"] = min(row["full_validation_trades"], row["part010_validation_trades"])
        row["min_validation_win_rate"] = min(row["full_validation_win_rate"], row["part010_validation_win_rate"])
        row["min_validation_net_pnl"] = min(row["full_validation_net_pnl"], row["part010_validation_net_pnl"])
        row["worst_validation_drawdown"] = min(row["full_validation_max_drawdown"], row["part010_validation_max_drawdown"])
        row["min_recent_net_pnl"] = min(row["full_recent_net_pnl"], row["part010_recent_net_pnl"])
        row["paired_strict_pass"] = bool(row["full_strict_pass"]) and bool(row["part010_strict_pass"])
        row["strict_3c_paired_pass"] = bool(row["paired_strict_pass"]) and fill == 3.0
        row["five_c_paired_pass"] = bool(row["paired_strict_pass"]) and fill == 5.0
        row["paired_score"] = paired_score(row, args)
        paired.append(row)
    return paired


def paired_score(row: dict[str, Any], args: argparse.Namespace) -> float:
    dd = abs(float(row["worst_validation_drawdown"]))
    sample_penalty = max(0, int(args.min_validation_trades) - int(row["min_validation_trades"])) * 25.0
    win_penalty = max(0.0, float(args.target_win_rate) - float(row["min_validation_win_rate"])) * 1000.0
    all_win_penalty = max(0.0, float(args.target_win_rate) - float(row["min_all_win_rate"])) * 750.0
    numerator = (
        float(row["min_validation_net_pnl"])
        + 0.35 * float(row["min_all_net_pnl"])
        + 0.50 * float(row["min_recent_net_pnl"])
        - sample_penalty
        - win_penalty
        - all_win_penalty
    )
    return round(numerator / max(dd, 1.0), 6)


def sort_row(row: dict[str, Any]) -> tuple[Any, ...]:
    dd = abs(float(row["validation_max_drawdown"]))
    return (
        bool(row["strict_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]) >= 0.60,
        float(row["validation_total_net_pnl"]) / max(dd, 1.0),
        float(row["recent_total_net_pnl"]),
        float(row["all_total_net_pnl"]),
    )


def sort_paired(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["strict_3c_paired_pass"]),
        bool(row["five_c_paired_pass"]),
        float(row["paired_score"]),
        float(row["min_validation_net_pnl"]),
        float(row["min_recent_net_pnl"]),
        float(row["min_all_net_pnl"]),
    )


def should_keep_trades(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        bool(row["strict_pass"])
        or float(row["validation_total_net_pnl"]) > 0
        or float(row["recent_total_net_pnl"]) > 0
        or int(row["validation_trades"]) >= int(args.min_validation_trades)
    )


def row_key(row: dict[str, Any]) -> str:
    return f"{row['candidate_key']}|{row['gate_name']}|{row['scenario_label']}|{row['scenario_key']}"


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Expanded Long Extended-Gate Scan",
        "",
        "## Summary",
        "",
        f"- selected candidates: {summary['selected_candidates']}",
        f"- gate mode: `{summary['gate_mode']}`; gate specs: {summary['gate_specs']}",
        f"- rows: {summary['rows']}; paired rows: {summary['paired_rows']}",
        f"- strict 3c paired passes: {summary['strict_3c_paired_passes']}",
        f"- 5c paired passes: {summary['five_c_paired_passes']}",
        "",
        "## Top Paired Rows",
        "",
        "| rank | 3c pass | 5c pass | fill | motif | strategy | gate | dir/q | val trades | val win | val net | all win | all net | recent | val DD | score |",
        "|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(summary["top_paired_rows"][:30], start=1):
        lines.append(
            f"| {index} | {row['strict_3c_paired_pass']} | {row['five_c_paired_pass']} | "
            f"{row['fill_through_cents']:g}c | `{row['motif']}` | `{short_strategy(row['candidate_key'])}` | "
            f"`{row['gate_feature']}` | {row['gate_direction']}/{format_quantile(row['gate_quantile'])} | "
            f"{row['min_validation_trades']} | {row['min_validation_win_rate']:.1%} | "
            f"${row['min_validation_net_pnl']:,.2f} | {row['min_all_win_rate']:.1%} | "
            f"${row['min_all_net_pnl']:,.2f} | ${row['min_recent_net_pnl']:,.2f} | "
            f"${row['worst_validation_drawdown']:,.2f} | {row['paired_score']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Source candidates come from the expanded-long limit-regime scan; this script does not retrain or search intraday best scores.",
            "- Extended gates use rolling prior-session quantiles with the current decision session excluded.",
            "- `prior_after` features are previous-session after-hours bars shifted to the next decision day.",
            "- `pre60` features are same-day 08:30-09:29 ET and known before post-open entries.",
            "- Limit-fill search starts at `signal_index + 1`; same-bar fills are not allowed.",
            "- Full-fill and 0.10% participation are paired; 3c and 5c trade-through are both tested.",
            "",
            "## Files",
            "",
            f"- selected candidates: `{summary['outputs']['selected_candidates']}`",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- paired CSV: `{summary['outputs']['paired_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def short_strategy(value: Any) -> str:
    text = str(value)
    if len(text) <= 90:
        return text
    return text[:87] + "..."


def format_quantile(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.2f}"


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
