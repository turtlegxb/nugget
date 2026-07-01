from __future__ import annotations

import argparse
import json
import math
import sys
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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_extended_activation_filters import build_fast_context_flags  # noqa: E402
from scan_tqqq_rolling_activation_monitor import MonitorSpec, enrich_monitor_trade, load_orders  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import FillScenario, replay_orders, safe_name  # noqa: E402
from validate_tqqq_monitor_deployment_start import (  # noqa: E402
    DeploymentMode,
    build_summary_row,
    replay_deployment_mode,
)


DEFAULT_DATA_DIR = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
DEFAULT_DATA = DEFAULT_DATA_DIR / "tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_CANDIDATE_DIR = (
    ROOT_DIR
    / "data/research/tqqq_extended_activation_filter_selected_candidates_polygon_refresh_20260627_v1"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_open_context_deployment_gate_scan_20260627_v1"


@dataclass(frozen=True)
class ExitSpec:
    label: str
    target: float
    stop: float
    max_hold: int


@dataclass(frozen=True)
class ScenarioSpec:
    label: str
    scenario: FillScenario


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan causal extended-time open-context gates on top of the current TQQQ "
            "deployment-reset monitor candidate."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--label", default="priorafter_lowtime_q20")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mode", choices=("curated", "broad"), default="curated")
    parser.add_argument("--features", default="", help="Optional comma-separated feature override for focused scans.")
    parser.add_argument("--quantiles", default="", help="Optional comma-separated quantile override for focused scans.")
    parser.add_argument("--directions", default="", help="Optional comma-separated direction override: high,low.")
    parser.add_argument("--scenarios", default="full,part010")
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--criterion", default="sum_gt_0")
    parser.add_argument("--deploy-date", default="")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--exit-adverse-cents", type=float, default=3.0)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-deploy-trades", type=int, default=30)
    parser.add_argument("--strong-min-deploy-trades", type=int, default=35)
    parser.add_argument("--write-top-trade-files", type=int, default=20)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    deploy_date = args.deploy_date or split_date
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_orders = load_orders(args.candidate_dir / f"{args.label}_orders.csv")
    feature_frame = load_extended_feature_frame(args.extended_features, session_dates)
    specs = build_gate_specs(
        feature_frame,
        args.mode,
        feature_override=parse_str_csv(args.features),
        quantile_override=parse_float_csv(args.quantiles),
        direction_override=parse_str_csv(args.directions),
    )
    flags, context_audit = build_fast_context_flags(
        feature_frame,
        specs,
        session_dates,
        min_history=int(args.context_min_history),
        window=int(args.context_window),
    )

    monitor_spec = MonitorSpec(
        window=int(args.window),
        min_history=int(args.window),
        criterion=str(args.criterion),
        warmup_action="block",
    )
    deployment_mode = DeploymentMode(
        key="prefill_training_shadow_equity_reset",
        description="Live equity resets at deployment; monitor is prefilled with prior completed shadow trades only.",
        prefill_training_shadow=True,
        process_training_orders=False,
        reset_equity_at_deploy=True,
        warmup_action="block",
    )
    exits = [
        ExitSpec("base_045_060_20", 0.45, 0.60, 20),
        ExitSpec("challenger_040_080_15", 0.40, 0.80, 15),
    ]
    scenarios = build_scenarios(args)
    gate_specs = [
        {
            "name": "no_extra_extended_gate",
            "feature": "none",
            "direction": "none",
            "quantile": math.nan,
            "pass_by_date": {session_date: True for session_date in session_dates},
        }
    ]
    for spec in specs:
        gate_specs.append({**spec, "pass_by_date": flags[str(spec["name"])]})

    rows: list[dict[str, Any]] = []
    trade_sets: dict[str, list[dict[str, Any]]] = {}
    for scenario_spec in scenarios:
        for gate in gate_specs:
            allowed_dates = {session_date for session_date, passed in gate["pass_by_date"].items() if passed}
            gated_orders_base = base_orders[base_orders["session_date"].isin(allowed_dates)].copy()
            for exit_spec in exits:
                orders = gated_orders_base.copy()
                orders["wf_target_per_share"] = exit_spec.target
                orders["wf_stop_per_share"] = exit_spec.stop
                orders["wf_max_hold_minutes"] = exit_spec.max_hold

                shadow_trades, shadow_audit = replay_orders(orders, sessions, args, scenario_spec.scenario)
                shadow_trades = [
                    enrich_monitor_trade(
                        {**trade, "strategy_key": f"{args.label}|extended_open_context_shadow|{scenario_spec.scenario.key}"}
                    )
                    for trade in shadow_trades
                ]
                trades, audit = replay_deployment_mode(
                    orders=orders,
                    sessions=sessions,
                    args=args,
                    scenario=scenario_spec.scenario,
                    shadow_trades=shadow_trades,
                    label=args.label,
                    spec=monitor_spec,
                    deploy_date=deploy_date,
                    mode=deployment_mode,
                )
                row = build_summary_row(
                    args=args,
                    mode_key=deployment_mode.key,
                    description=deployment_mode.description,
                    trades=trades,
                    audit=audit,
                    deploy_date=deploy_date,
                    recent_start=recent_start,
                    scenario=scenario_spec.scenario,
                    shadow_audit=shadow_audit,
                )
                row.update(
                    {
                        "scenario_label": scenario_spec.label,
                        "gate_name": gate["name"],
                        "gate_feature": gate["feature"],
                        "gate_direction": gate["direction"],
                        "gate_quantile": gate["quantile"],
                        "gate_pass_sessions": len(allowed_dates),
                        "source_orders": int(len(base_orders)),
                        "gated_orders": int(len(orders)),
                        "exit_label": exit_spec.label,
                        "target_per_share": exit_spec.target,
                        "stop_per_share": exit_spec.stop,
                        "max_hold_minutes": exit_spec.max_hold,
                        "shadow_trades": int(len(shadow_trades)),
                        "shadow_total_net_pnl": round(sum(float(trade["net_pnl"]) for trade in shadow_trades), 6),
                    }
                )
                row["gate_pass"] = (
                    bool(row["deployment_pass"])
                    and float(row["deploy_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6
                )
                row["strong_gate_pass"] = bool(row["gate_pass"]) and int(row["deploy_trades"]) >= int(
                    args.strong_min_deploy_trades
                )
                rows.append(row)
                trade_sets[row_key(row)] = trades

    annotate_improvement(rows)
    rows.sort(key=sort_key, reverse=True)
    paired_rows = paired_summary(rows)
    summary_csv = args.out_dir / "extended_open_context_gate_summary.csv"
    paired_csv = args.out_dir / "extended_open_context_gate_paired_summary.csv"
    summary_json = args.out_dir / "extended_open_context_gate_summary.json"
    context_csv = args.out_dir / "extended_open_context_gate_context_audit.csv"
    report_path = args.out_dir / "extended_open_context_gate_report.md"
    write_rows(summary_csv, rows)
    write_rows(paired_csv, paired_rows)
    write_rows(context_csv, context_audit)

    trade_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = row_key(row)
        path = args.out_dir / f"{safe_name(key)}_trades.csv"
        write_rows(path, trade_sets[key])
        trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "extended_features": str(args.extended_features),
        "candidate_dir": str(args.candidate_dir),
        "label": args.label,
        "out_dir": str(args.out_dir),
        "mode": args.mode,
        "split_date": split_date,
        "deploy_date": deploy_date,
        "recent_start": recent_start.isoformat(),
        "scenarios": [scenario.label for scenario in scenarios],
        "monitor": {
            "window": monitor_spec.window,
            "criterion": monitor_spec.criterion,
            "warmup_action": monitor_spec.warmup_action,
        },
        "gate_specs": len(specs),
        "rows": len(rows),
        "paired_rows": len(paired_rows),
        "gate_passes": sum(1 for row in rows if row["gate_pass"]),
        "strong_gate_passes": sum(1 for row in rows if row["strong_gate_pass"]),
        "top_rows": rows[:40],
        "top_paired_rows": paired_rows[:40],
        "trade_files": trade_files,
        "audit": {
            "entry_orders_start_from_selected_priorafter_lowtime_candidate": True,
            "extended_thresholds_use_prior_sessions_only": True,
            "prior_after_features_shifted_to_next_decision_day": True,
            "premarket_features_known_by_0929_et": True,
            "shadow_trades_are_recomputed_for_each_gate_exit_and_scenario": True,
            "deployment_equity_resets_to_initial_capital": True,
            "monitor_prefill_uses_only_pre_deploy_shadow_trades": True,
            "current_signal_uses_only_shadow_trades_exited_before_signal": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "outputs": {
            "summary_csv": str(summary_csv),
            "paired_csv": str(paired_csv),
            "summary_json": str(summary_json),
            "context_audit_csv": str(context_csv),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_extended_feature_frame(path: Path, session_dates: list[str]) -> pd.DataFrame:
    extended = pd.read_csv(path).sort_values("session_date").reset_index(drop=True)
    extended["session_date"] = extended["session_date"].astype(str)
    features = extended.set_index("session_date").reindex(session_dates).reset_index()
    return features.rename(columns={"index": "session_date"})


def build_scenarios(args: argparse.Namespace) -> list[ScenarioSpec]:
    selected = {item.strip().lower() for item in str(args.scenarios).split(",") if item.strip()}
    scenarios: list[ScenarioSpec] = []
    if "full" in selected:
        scenarios.append(
            ScenarioSpec(
                "full",
                FillScenario(
                    fill_through_cents=float(args.fill_through_cents),
                    entry_participation_pct=100.0,
                    min_fill_fraction=1.0,
                    exit_adverse_cents=float(args.exit_adverse_cents),
                ),
            )
        )
    if "part010" in selected:
        scenarios.append(
            ScenarioSpec(
                "part010",
                FillScenario(
                    fill_through_cents=float(args.fill_through_cents),
                    entry_participation_pct=0.10,
                    min_fill_fraction=0.25,
                    exit_adverse_cents=float(args.exit_adverse_cents),
                ),
            )
        )
    if not scenarios:
        raise ValueError("No scenarios selected. Use --scenarios full,part010")
    return scenarios


def build_gate_specs(
    features: pd.DataFrame,
    mode: str,
    feature_override: list[str] | None = None,
    quantile_override: list[float] | None = None,
    direction_override: list[str] | None = None,
) -> list[dict[str, Any]]:
    if feature_override:
        feature_names = feature_override
    elif mode == "curated":
        feature_names = curated_feature_names(features)
    else:
        feature_names = broad_feature_names(features)
    quantiles = quantile_override or [0.20, 0.35, 0.50, 0.65, 0.80]
    directions = direction_override or ["high", "low"]
    specs: list[dict[str, Any]] = []
    available = set(features.columns)
    for feature in feature_names:
        if feature not in available or not pd.api.types.is_numeric_dtype(features[feature]):
            continue
        for direction in directions:
            if direction not in {"high", "low"}:
                raise ValueError(f"Unsupported direction: {direction}")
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


def parse_str_csv(text: str) -> list[str]:
    return [item.strip() for item in str(text).split(",") if item.strip()]


def parse_float_csv(text: str) -> list[float]:
    values: list[float] = []
    for item in str(text).split(","):
        item = item.strip()
        if item:
            values.append(float(item))
    return values


def curated_feature_names(features: pd.DataFrame) -> list[str]:
    names: list[str] = []
    windows = ("pre60", "prior_after", "prior_after_last60")
    metrics = (
        "return_pct",
        "range_pct",
        "close_pos",
        "realized_vol",
        "up_bar_ratio",
        "slope_per_minute_pct",
        "last_bar_return_pct",
        "max_runup_pct",
        "max_drawdown_pct",
        "net_vs_range",
    )
    timing_metrics = (
        "high_time_pos",
        "low_time_pos",
        "close_from_high_pct",
        "close_from_low_pct",
    )
    for symbol in ("tqqq", "qqq"):
        for window in windows:
            for metric in metrics:
                names.append(f"{symbol}_path_{window}_{metric}")
            if window in ("pre60", "prior_after"):
                for metric in timing_metrics:
                    names.append(f"{symbol}_path_{window}_{metric}")
        names.extend(
            [
                f"{symbol}_path_pre_vs_prior_after_close_pct",
                f"{symbol}_path_pre_open_vs_prior_after_close_pct",
                f"{symbol}_path_pre60_vs_prior_after_close_pct",
            ]
        )
    names.extend(
        [
            "x_path_qqq_spy_pre60_spread_pct",
            "x_path_qqq_spy_prior_after_spread_pct",
            "x_path_qqq_spy_prior_after_last60_spread_pct",
        ]
    )
    return [name for name in dict.fromkeys(names) if name in features.columns]


def broad_feature_names(features: pd.DataFrame) -> list[str]:
    allowed_prefixes = ("tqqq_path_", "qqq_path_", "x_path_qqq_spy_")
    allowed_tokens = ("pre60", "prior_after")
    normalized_tokens = (
        "return_pct",
        "range_pct",
        "close_pos",
        "realized_vol",
        "up_bar_ratio",
        "slope_per_minute_pct",
        "last_bar_return_pct",
        "high_time_pos",
        "low_time_pos",
        "from_high",
        "from_low",
        "max_runup",
        "max_drawdown",
        "net_vs_range",
        "spread_pct",
    )
    blocked_tokens = ("rows", "complete_ratio", "volume", "dollar_volume", "_open", "_high", "_low", "_close")
    names: list[str] = []
    for column in features.columns:
        if not column.startswith(allowed_prefixes):
            continue
        if not any(token in column for token in allowed_tokens):
            continue
        if not any(token in column for token in normalized_tokens):
            continue
        if any(token in column for token in blocked_tokens) and not any(token in column for token in normalized_tokens):
            continue
        if pd.api.types.is_numeric_dtype(features[column]):
            names.append(column)
    return names


def annotate_improvement(rows: list[dict[str, Any]]) -> None:
    baselines: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if row["gate_name"] == "no_extra_extended_gate":
            baselines[(str(row["scenario_label"]), str(row["exit_label"]))] = row
    for row in rows:
        base = baselines.get((str(row["scenario_label"]), str(row["exit_label"])))
        if not base:
            row["improves_exit_baseline"] = False
            row["delta_deploy_net_pnl"] = 0.0
            row["delta_deploy_win_rate"] = 0.0
            row["delta_recent_net_pnl"] = 0.0
            row["delta_deploy_max_drawdown"] = 0.0
            continue
        row["delta_deploy_net_pnl"] = round(float(row["deploy_total_net_pnl"]) - float(base["deploy_total_net_pnl"]), 6)
        row["delta_deploy_win_rate"] = round(float(row["deploy_win_rate"]) - float(base["deploy_win_rate"]), 6)
        row["delta_recent_net_pnl"] = round(float(row["recent_total_net_pnl"]) - float(base["recent_total_net_pnl"]), 6)
        row["delta_deploy_max_drawdown"] = round(float(row["deploy_max_drawdown"]) - float(base["deploy_max_drawdown"]), 6)
        row["improves_exit_baseline"] = (
            str(row["gate_name"]) != "no_extra_extended_gate"
            and bool(row["gate_pass"])
            and int(row["deploy_trades"]) >= 25
            and float(row["delta_deploy_net_pnl"]) > 0
            and float(row["delta_recent_net_pnl"]) >= 0
            and float(row["deploy_win_rate"]) >= float(base["deploy_win_rate"])
        )


def paired_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault((str(row["gate_name"]), str(row["exit_label"])), {})[str(row["scenario_label"])] = row
    paired: list[dict[str, Any]] = []
    for (gate_name, exit_label), scenarios in by_key.items():
        full = scenarios.get("full")
        part = scenarios.get("part010")
        if not full or not part:
            continue
        min_net = min(float(full["deploy_total_net_pnl"]), float(part["deploy_total_net_pnl"]))
        min_recent = min(float(full["recent_total_net_pnl"]), float(part["recent_total_net_pnl"]))
        min_win = min(float(full["deploy_win_rate"]), float(part["deploy_win_rate"]))
        min_trades = min(int(full["deploy_trades"]), int(part["deploy_trades"]))
        worst_drawdown = min(float(full["deploy_max_drawdown"]), float(part["deploy_max_drawdown"]))
        paired.append(
            {
                "gate_name": gate_name,
                "exit_label": exit_label,
                "gate_feature": full["gate_feature"],
                "gate_direction": full["gate_direction"],
                "gate_quantile": full["gate_quantile"],
                "full_trades": int(full["deploy_trades"]),
                "full_win_rate": float(full["deploy_win_rate"]),
                "full_net_pnl": float(full["deploy_total_net_pnl"]),
                "full_max_drawdown": float(full["deploy_max_drawdown"]),
                "full_recent_net_pnl": float(full["recent_total_net_pnl"]),
                "full_delta_net_pnl": float(full["delta_deploy_net_pnl"]),
                "full_improves": bool(full["improves_exit_baseline"]),
                "part010_trades": int(part["deploy_trades"]),
                "part010_win_rate": float(part["deploy_win_rate"]),
                "part010_net_pnl": float(part["deploy_total_net_pnl"]),
                "part010_max_drawdown": float(part["deploy_max_drawdown"]),
                "part010_recent_net_pnl": float(part["recent_total_net_pnl"]),
                "part010_delta_net_pnl": float(part["delta_deploy_net_pnl"]),
                "part010_improves": bool(part["improves_exit_baseline"]),
                "min_trades": min_trades,
                "min_win_rate": min_win,
                "min_net_pnl": min_net,
                "min_recent_net_pnl": min_recent,
                "worst_drawdown": worst_drawdown,
                "both_strong_pass": bool(full["strong_gate_pass"]) and bool(part["strong_gate_pass"]),
                "both_improve": bool(full["improves_exit_baseline"]) and bool(part["improves_exit_baseline"]),
                "paired_score": paired_score(full, part),
            }
        )
    paired.sort(
        key=lambda row: (
            bool(row["both_improve"]),
            bool(row["both_strong_pass"]),
            float(row["paired_score"]),
            int(row["min_trades"]),
            float(row["min_net_pnl"]),
            float(row["min_recent_net_pnl"]),
        ),
        reverse=True,
    )
    return paired


def paired_score(full: dict[str, Any], part: dict[str, Any]) -> float:
    min_net = min(float(full["deploy_total_net_pnl"]), float(part["deploy_total_net_pnl"]))
    min_recent = min(float(full["recent_total_net_pnl"]), float(part["recent_total_net_pnl"]))
    worst_drawdown = abs(min(float(full["deploy_max_drawdown"]), float(part["deploy_max_drawdown"])))
    sample_penalty = max(0, 35 - min(int(full["deploy_trades"]), int(part["deploy_trades"]))) * 50.0
    return round((min_net + 0.5 * min_recent - sample_penalty) / max(worst_drawdown, 1.0), 6)


def row_key(row: dict[str, Any]) -> str:
    return (
        f"{row['scenario_label']}__{row['exit_label']}__{row['gate_name']}__"
        f"target{float(row['target_per_share']):.2f}_stop{float(row['stop_per_share']):.2f}_hold{int(row['max_hold_minutes'])}"
    )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    drawdown = abs(float(row["deploy_max_drawdown"]))
    score = float(row["deploy_total_net_pnl"]) / max(drawdown, 1.0)
    return (
        bool(row["strong_gate_pass"]),
        bool(row["improves_exit_baseline"]),
        bool(row["gate_pass"]),
        int(row["deploy_trades"]) >= 35,
        score,
        float(row["deploy_total_net_pnl"]),
        float(row["deploy_win_rate"]),
        float(row["recent_total_net_pnl"]),
        -drawdown,
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended Open-Context Deployment Gate Scan",
        "",
        "## Summary",
        "",
        f"- label: `{summary['label']}`",
        f"- mode: `{summary['mode']}`",
        f"- split date: `{summary['split_date']}`; deploy date: `{summary['deploy_date']}`",
        f"- scenarios: `{', '.join(summary['scenarios'])}`",
        f"- gate specs: {summary['gate_specs']}; rows: {summary['rows']}; paired rows: {summary['paired_rows']}; passes: {summary['gate_passes']}; strong passes: {summary['strong_gate_passes']}",
        "",
        "## Top Paired Rows",
        "",
        "| rank | both improve | both strong | exit | gate | dir/q | min trades | min win | min net | worst DD | min recent | full net | part010 net | score |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary["top_paired_rows"][:25], start=1):
        lines.append(
            f"| {idx} | {row['both_improve']} | {row['both_strong_pass']} | `{row['exit_label']}` | "
            f"`{row['gate_feature']}` | {row['gate_direction']}/{format_quantile(row['gate_quantile'])} | "
            f"{row['min_trades']} | {row['min_win_rate']:.1%} | ${row['min_net_pnl']:,.2f} | "
            f"${row['worst_drawdown']:,.2f} | ${row['min_recent_net_pnl']:,.2f} | "
            f"${row['full_net_pnl']:,.2f} | ${row['part010_net_pnl']:,.2f} | {row['paired_score']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Top Single-Scenario Rows",
        "",
        "| rank | scenario | strong | improves | pass | exit | gate | dir/q | trades | win | net | max DD | recent net | delta net | delta recent | orders |",
        "|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, row in enumerate(summary["top_rows"][:30], start=1):
        lines.append(
            f"| {idx} | `{row['scenario_label']}` | {row['strong_gate_pass']} | {row['improves_exit_baseline']} | "
            f"{row['gate_pass']} | `{row['exit_label']}` | `{row['gate_feature']}` | "
            f"{row['gate_direction']}/{format_quantile(row['gate_quantile'])} | "
            f"{row['deploy_trades']} | {row['deploy_win_rate']:.1%} | ${row['deploy_total_net_pnl']:,.2f} | "
            f"${row['deploy_max_drawdown']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"${row['delta_deploy_net_pnl']:,.2f} | ${row['delta_recent_net_pnl']:,.2f} | {row['gated_orders']} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Extended thresholds are rolling quantiles shifted by one session.",
            "- `prior_after` features are previous-session after-hours bars shifted to the next decision day.",
            "- `pre60` features are same-day 08:30-09:29 ET and known before regular-session entries in this strategy.",
            "- Shadow trades are recomputed for each gate, exit, and fill scenario.",
            "- Deployment uses equity reset with prefilled pre-deploy shadow history.",
            "- No intraday best-score quota or same-day future regular-session selection is used.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def format_quantile(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
