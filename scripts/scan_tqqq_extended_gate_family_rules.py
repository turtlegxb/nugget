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
from scan_tqqq_extended_open_context_deployment_gates import (  # noqa: E402
    ExitSpec,
    ScenarioSpec,
    build_scenarios,
    load_extended_feature_frame,
)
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
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_gate_family_rules_20260627_v1"


@dataclass(frozen=True)
class ComponentSpec:
    feature: str
    direction: str
    quantile: float

    @property
    def name(self) -> str:
        return f"{self.feature}_{self.direction}_pastq{self.quantile:.2f}"


@dataclass(frozen=True)
class FamilyRule:
    label: str
    combiner: str
    components: tuple[ComponentSpec, ...]

    @property
    def gate_name(self) -> str:
        if not self.components:
            return "no_extra_extended_gate"
        return self.label


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay a small family of causal extended-time gate rules for the TQQQ paper strategy."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--label", default="priorafter_lowtime_q20")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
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
    parser.add_argument("--write-trade-files", action="store_true")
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
    rules = build_family_rules(feature_frame)
    component_specs = sorted(
        {component.name: component for rule in rules for component in rule.components}.values(),
        key=lambda item: item.name,
    )
    flags, component_audit = build_fast_context_flags(
        feature_frame,
        [
            {
                "name": component.name,
                "feature": component.feature,
                "direction": component.direction,
                "quantile": component.quantile,
            }
            for component in component_specs
        ],
        session_dates,
        min_history=int(args.context_min_history),
        window=int(args.context_window),
    )
    rule_flags = build_rule_flags(rules, flags, session_dates)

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

    rows: list[dict[str, Any]] = []
    trade_sets: dict[str, list[dict[str, Any]]] = {}
    for scenario_spec in scenarios:
        for rule in rules:
            allowed_dates = {session_date for session_date, passed in rule_flags[rule.label].items() if passed}
            gated_orders_base = base_orders[base_orders["session_date"].isin(allowed_dates)].copy()
            for exit_spec in exits:
                orders = gated_orders_base.copy()
                orders["wf_target_per_share"] = exit_spec.target
                orders["wf_stop_per_share"] = exit_spec.stop
                orders["wf_max_hold_minutes"] = exit_spec.max_hold
                shadow_trades, shadow_audit = replay_orders(orders, sessions, args, scenario_spec.scenario)
                shadow_trades = [
                    enrich_monitor_trade(
                        {**trade, "strategy_key": f"{args.label}|extended_family_shadow|{scenario_spec.scenario.key}"}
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
                        "rule_label": rule.label,
                        "combiner": rule.combiner,
                        "component_count": len(rule.components),
                        "components": ";".join(component.name for component in rule.components),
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
                row["family_pass"] = (
                    bool(row["deployment_pass"])
                    and float(row["deploy_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6
                )
                row["strong_family_pass"] = bool(row["family_pass"]) and int(row["deploy_trades"]) >= int(
                    args.strong_min_deploy_trades
                )
                rows.append(row)
                key = row_key(row)
                if args.write_trade_files:
                    trade_sets[key] = trades

    annotate_improvement(rows)
    rows.sort(key=sort_key, reverse=True)
    paired_rows = paired_summary(rows)
    summary_csv = args.out_dir / "extended_gate_family_rule_summary.csv"
    paired_csv = args.out_dir / "extended_gate_family_rule_paired_summary.csv"
    component_csv = args.out_dir / "extended_gate_family_component_audit.csv"
    summary_json = args.out_dir / "extended_gate_family_rule_summary.json"
    report_path = args.out_dir / "extended_gate_family_rule_report.md"
    write_rows(summary_csv, rows)
    write_rows(paired_csv, paired_rows)
    write_rows(component_csv, component_audit)

    trade_files: dict[str, str] = {}
    if args.write_trade_files:
        for key, trades in trade_sets.items():
            path = args.out_dir / f"{safe_name(key)}_trades.csv"
            write_rows(path, trades)
            trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "extended_features": str(args.extended_features),
        "candidate_dir": str(args.candidate_dir),
        "label": args.label,
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "deploy_date": deploy_date,
        "recent_start": recent_start.isoformat(),
        "scenarios": [scenario.label for scenario in scenarios],
        "rules": len(rules),
        "rows": len(rows),
        "paired_rows": len(paired_rows),
        "top_rows": rows[:30],
        "top_paired_rows": paired_rows[:30],
        "trade_files": trade_files,
        "audit": {
            "family_rules_use_only_predefined_extended_features": True,
            "component_thresholds_use_prior_sessions_only": True,
            "prior_after_features_shifted_to_next_decision_day": True,
            "shadow_trades_are_recomputed_for_each_rule_exit_and_scenario": True,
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
            "component_audit_csv": str(component_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_family_rules(features: pd.DataFrame) -> list[FamilyRule]:
    qqq_pa_q20 = ComponentSpec("qqq_path_prior_after_max_runup_pct", "high", 0.20)
    qqq_pa_q35 = ComponentSpec("qqq_path_prior_after_max_runup_pct", "high", 0.35)
    tqqq_pa_q20 = ComponentSpec("tqqq_path_prior_after_max_runup_pct", "high", 0.20)
    tqqq_pa_q35 = ComponentSpec("tqqq_path_prior_after_max_runup_pct", "high", 0.35)
    qqq_pre60_q20 = ComponentSpec("qqq_path_pre60_max_runup_pct", "high", 0.20)
    qqq_pre60_q35 = ComponentSpec("qqq_path_pre60_max_runup_pct", "high", 0.35)
    tqqq_pre60_q20 = ComponentSpec("tqqq_path_pre60_max_runup_pct", "high", 0.20)
    tqqq_pre60_q35 = ComponentSpec("tqqq_path_pre60_max_runup_pct", "high", 0.35)
    candidates = [
        FamilyRule("no_extra_extended_gate", "all", ()),
        FamilyRule("qqq_priorafter_runup_q20", "all", (qqq_pa_q20,)),
        FamilyRule("qqq_priorafter_runup_q35", "all", (qqq_pa_q35,)),
        FamilyRule("tqqq_priorafter_runup_q20", "all", (tqqq_pa_q20,)),
        FamilyRule("tqqq_priorafter_runup_q35", "all", (tqqq_pa_q35,)),
        FamilyRule("either_symbol_priorafter_runup_q20", "any", (qqq_pa_q20, tqqq_pa_q20)),
        FamilyRule("either_symbol_priorafter_runup_q35", "any", (qqq_pa_q35, tqqq_pa_q35)),
        FamilyRule("both_symbols_priorafter_runup_q20", "all", (qqq_pa_q20, tqqq_pa_q20)),
        FamilyRule("both_symbols_priorafter_runup_q35", "all", (qqq_pa_q35, tqqq_pa_q35)),
        FamilyRule("qqq_pre60_runup_q20", "all", (qqq_pre60_q20,)),
        FamilyRule("qqq_pre60_runup_q35", "all", (qqq_pre60_q35,)),
        FamilyRule("tqqq_pre60_runup_q20", "all", (tqqq_pre60_q20,)),
        FamilyRule("tqqq_pre60_runup_q35", "all", (tqqq_pre60_q35,)),
        FamilyRule("either_symbol_pre60_runup_q20", "any", (qqq_pre60_q20, tqqq_pre60_q20)),
        FamilyRule("either_symbol_pre60_runup_q35", "any", (qqq_pre60_q35, tqqq_pre60_q35)),
        FamilyRule("both_symbols_pre60_runup_q20", "all", (qqq_pre60_q20, tqqq_pre60_q20)),
        FamilyRule("both_symbols_pre60_runup_q35", "all", (qqq_pre60_q35, tqqq_pre60_q35)),
        FamilyRule("qqq_priorafter_q20_and_pre60_q20", "all", (qqq_pa_q20, qqq_pre60_q20)),
        FamilyRule("qqq_priorafter_q35_and_pre60_q20", "all", (qqq_pa_q35, qqq_pre60_q20)),
        FamilyRule("qqq_priorafter_q20_and_pre60_q35", "all", (qqq_pa_q20, qqq_pre60_q35)),
        FamilyRule("qqq_priorafter_q35_and_pre60_q35", "all", (qqq_pa_q35, qqq_pre60_q35)),
        FamilyRule("tqqq_priorafter_q20_and_pre60_q20", "all", (tqqq_pa_q20, tqqq_pre60_q20)),
        FamilyRule("tqqq_priorafter_q35_and_pre60_q20", "all", (tqqq_pa_q35, tqqq_pre60_q20)),
        FamilyRule("tqqq_priorafter_q20_and_pre60_q35", "all", (tqqq_pa_q20, tqqq_pre60_q35)),
        FamilyRule("tqqq_priorafter_q35_and_pre60_q35", "all", (tqqq_pa_q35, tqqq_pre60_q35)),
        FamilyRule("qqq_priorafter_or_pre60_runup_q20", "any", (qqq_pa_q20, qqq_pre60_q20)),
        FamilyRule("qqq_priorafter_or_pre60_runup_q35", "any", (qqq_pa_q35, qqq_pre60_q35)),
        FamilyRule("tqqq_priorafter_or_pre60_runup_q20", "any", (tqqq_pa_q20, tqqq_pre60_q20)),
        FamilyRule("tqqq_priorafter_or_pre60_runup_q35", "any", (tqqq_pa_q35, tqqq_pre60_q35)),
    ]
    available = set(features.columns)
    return [
        rule
        for rule in candidates
        if all(component.feature in available and pd.api.types.is_numeric_dtype(features[component.feature]) for component in rule.components)
    ]


def build_rule_flags(
    rules: list[FamilyRule],
    component_flags: dict[str, dict[str, bool]],
    session_dates: list[str],
) -> dict[str, dict[str, bool]]:
    out: dict[str, dict[str, bool]] = {}
    for rule in rules:
        if not rule.components:
            out[rule.label] = {session_date: True for session_date in session_dates}
            continue
        component_maps = [component_flags[component.name] for component in rule.components]
        if rule.combiner == "all":
            out[rule.label] = {
                session_date: all(component_map.get(session_date, False) for component_map in component_maps)
                for session_date in session_dates
            }
        elif rule.combiner == "any":
            out[rule.label] = {
                session_date: any(component_map.get(session_date, False) for component_map in component_maps)
                for session_date in session_dates
            }
        else:
            raise ValueError(f"Unsupported combiner: {rule.combiner}")
    return out


def annotate_improvement(rows: list[dict[str, Any]]) -> None:
    baselines: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if row["rule_label"] == "no_extra_extended_gate":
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
            str(row["rule_label"]) != "no_extra_extended_gate"
            and bool(row["family_pass"])
            and int(row["deploy_trades"]) >= 25
            and float(row["delta_deploy_net_pnl"]) > 0
            and float(row["delta_recent_net_pnl"]) >= 0
            and float(row["deploy_win_rate"]) >= float(base["deploy_win_rate"])
        )


def paired_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault((str(row["rule_label"]), str(row["exit_label"])), {})[str(row["scenario_label"])] = row
    paired: list[dict[str, Any]] = []
    for (rule_label, exit_label), scenarios in by_key.items():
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
                "rule_label": rule_label,
                "exit_label": exit_label,
                "combiner": full["combiner"],
                "components": full["components"],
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
                "both_strong_pass": bool(full["strong_family_pass"]) and bool(part["strong_family_pass"]),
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
        f"{row['scenario_label']}__{row['exit_label']}__{row['rule_label']}__"
        f"target{float(row['target_per_share']):.2f}_stop{float(row['stop_per_share']):.2f}_hold{int(row['max_hold_minutes'])}"
    )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    drawdown = abs(float(row["deploy_max_drawdown"]))
    score = float(row["deploy_total_net_pnl"]) / max(drawdown, 1.0)
    return (
        bool(row["strong_family_pass"]),
        bool(row["improves_exit_baseline"]),
        bool(row["family_pass"]),
        int(row["deploy_trades"]) >= 35,
        score,
        float(row["deploy_total_net_pnl"]),
        float(row["deploy_win_rate"]),
        float(row["recent_total_net_pnl"]),
        -drawdown,
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended Gate Family Rule Scan",
        "",
        "## Summary",
        "",
        f"- label: `{summary['label']}`",
        f"- split date: `{summary['split_date']}`; deploy date: `{summary['deploy_date']}`",
        f"- scenarios: `{', '.join(summary['scenarios'])}`",
        f"- rules: {summary['rules']}; rows: {summary['rows']}; paired rows: {summary['paired_rows']}",
        "",
        "## Top Paired Rows",
        "",
        "| rank | both improve | both strong | rule | exit | min trades | min win | min net | worst DD | min recent | full net | part010 net | score |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary["top_paired_rows"][:20], start=1):
        lines.append(
            f"| {idx} | {row['both_improve']} | {row['both_strong_pass']} | `{row['rule_label']}` | "
            f"`{row['exit_label']}` | {row['min_trades']} | {row['min_win_rate']:.1%} | "
            f"${row['min_net_pnl']:,.2f} | ${row['worst_drawdown']:,.2f} | ${row['min_recent_net_pnl']:,.2f} | "
            f"${row['full_net_pnl']:,.2f} | ${row['part010_net_pnl']:,.2f} | {row['paired_score']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Component thresholds use rolling prior-session quantiles shifted by one session.",
            "- Family rules are fixed before replay; there is no daily best-score or intraday future selection.",
            "- Deployment uses equity reset with prefilled pre-deploy shadow history.",
            "- Shadow trades are recomputed for every family rule, exit, and fill scenario.",
            "- Treat this as robustness analysis, not production approval.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
