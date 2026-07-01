from __future__ import annotations

import argparse
import json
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

from build_tqqq_live_paper_decision_ledger import BranchSpec, build_gate_flags  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_rolling_activation_monitor import MonitorSpec, enrich_monitor_trade, load_orders  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import FillScenario, parse_float_csv, replay_orders  # noqa: E402
from validate_tqqq_monitor_deployment_start import (  # noqa: E402
    DeploymentMode,
    build_summary_row,
    replay_deployment_mode,
)


DEFAULT_DATA_DIR = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
DEFAULT_DATA = DEFAULT_DATA_DIR / "tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_QQQ_DATA = DEFAULT_DATA_DIR / "qqq_1m_730d_polygon_refresh.csv"
DEFAULT_SPY_DATA = DEFAULT_DATA_DIR / "spy_1m_730d_polygon_refresh.csv"
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_CANDIDATE_DIR = (
    ROOT_DIR
    / "data/research/tqqq_extended_activation_filter_selected_candidates_polygon_refresh_20260627_v1"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_gate_soft_sizing_20260627_v1"


@dataclass(frozen=True)
class SizeVariant:
    label: str
    weak_scale: float
    hard_filter: bool = False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare hard extended gate versus soft weak-state position-size reductions."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qqq-data", type=Path, default=DEFAULT_QQQ_DATA)
    parser.add_argument("--spy-data", type=Path, default=DEFAULT_SPY_DATA)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--label", default="priorafter_lowtime_q20")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--deploy-date", default="")
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--criterion", default="sum_gt_0")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", default="3,5")
    parser.add_argument("--exit-adverse-cents", default="3")
    parser.add_argument("--participation-scenarios", default="full,part010")
    parser.add_argument("--weak-scales", default="0.25,0.50,0.75,1.00")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-deploy-trades", type=int, default=30)
    parser.add_argument("--strong-min-deploy-trades", type=int, default=35)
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
    gate_branch = BranchSpec(
        "extended_gate_challenger_qqq_priorafter_runup_q35",
        0.45,
        0.60,
        20,
        "qqq_path_prior_after_max_runup_pct",
        "high",
        0.35,
    )
    gate_flags = build_gate_flags(args, session_dates, [gate_branch])[gate_branch.gate_name]
    variants = [SizeVariant("baseline_full_size", 1.0), SizeVariant("hard_gate_weak_scale_0", 0.0, True)]
    for scale in parse_float_csv(args.weak_scales):
        variants.append(SizeVariant(f"soft_weak_scale_{safe_scale(scale)}", scale))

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

    rows: list[dict[str, Any]] = []
    for scenario_label, scenario in build_scenarios(args):
        for variant in variants:
            orders = build_variant_orders(base_orders, gate_flags, variant)
            shadow_trades, shadow_audit = replay_orders(orders, sessions, args, scenario)
            shadow_trades = [
                enrich_monitor_trade({**trade, "strategy_key": f"{variant.label}|shadow|{scenario.key}"})
                for trade in shadow_trades
            ]
            trades, audit = replay_deployment_mode(
                orders=orders,
                sessions=sessions,
                args=args,
                scenario=scenario,
                shadow_trades=shadow_trades,
                label=variant.label,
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
                scenario=scenario,
                shadow_audit=shadow_audit,
            )
            row.update(
                {
                    "variant": variant.label,
                    "weak_scale": variant.weak_scale,
                    "hard_filter": variant.hard_filter,
                    "scenario_label": scenario_label,
                    "fill_through_cents": scenario.fill_through_cents,
                    "entry_participation_pct": scenario.entry_participation_pct,
                    "min_fill_fraction": scenario.min_fill_fraction,
                    "exit_adverse_cents": scenario.exit_adverse_cents,
                    "source_orders": int(len(base_orders)),
                    "variant_orders": int(len(orders)),
                    "weak_orders": int((~base_orders["session_date"].map(gate_flags).fillna(False).astype(bool)).sum()),
                }
            )
            row.update(pass_flags(row, args))
            rows.append(row)

    annotate_vs_baseline(rows)
    paired_rows = paired_rows_by_variant(rows)
    rows.sort(key=sort_key, reverse=True)
    paired_rows.sort(key=sort_paired_key, reverse=True)

    summary_csv = args.out_dir / "extended_gate_soft_sizing_summary.csv"
    paired_csv = args.out_dir / "extended_gate_soft_sizing_paired.csv"
    summary_json = args.out_dir / "extended_gate_soft_sizing_summary.json"
    report_path = args.out_dir / "extended_gate_soft_sizing_report.md"
    write_rows(summary_csv, rows)
    write_rows(paired_csv, paired_rows)
    summary = {
        "data": str(args.data),
        "candidate_dir": str(args.candidate_dir),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "deploy_date": deploy_date,
        "recent_start": recent_start.isoformat(),
        "rows": len(rows),
        "paired_rows": len(paired_rows),
        "audit": {
            "uses_selected_orders_without_retraining": True,
            "only_changes_weak_state_position_scale": True,
            "gate_threshold_uses_prior_sessions_only": True,
            "prior_after_features_shifted_to_next_decision_day": True,
            "monitor_prefill_uses_only_pre_deploy_shadow_trades": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "top_paired_rows": paired_rows[:30],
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


def build_variant_orders(base_orders: pd.DataFrame, gate_flags: dict[str, bool], variant: SizeVariant) -> pd.DataFrame:
    orders = base_orders.copy()
    gate_pass = orders["session_date"].map(gate_flags).fillna(False).astype(bool)
    if variant.hard_filter:
        orders = orders[gate_pass].copy()
        gate_pass = orders["session_date"].map(gate_flags).fillna(False).astype(bool)
    base_scale = pd.to_numeric(orders.get("wf_position_scale", 1.0), errors="coerce").fillna(1.0)
    orders["wf_position_scale"] = base_scale.where(gate_pass, base_scale * float(variant.weak_scale))
    orders["extended_runup_gate_pass"] = gate_pass
    return orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def build_scenarios(args: argparse.Namespace) -> list[tuple[str, FillScenario]]:
    selected = {item.strip().lower() for item in str(args.participation_scenarios).split(",") if item.strip()}
    scenarios: list[tuple[str, FillScenario]] = []
    for fill in parse_float_csv(args.fill_through_cents):
        for exit_adv in parse_float_csv(args.exit_adverse_cents):
            if "full" in selected:
                scenarios.append(
                    (
                        "full",
                        FillScenario(fill, 100.0, 1.0, exit_adv),
                    )
                )
            if "part010" in selected:
                scenarios.append(
                    (
                        "part010",
                        FillScenario(fill, 0.10, 0.25, exit_adv),
                    )
                )
    return scenarios


def pass_flags(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    pass_basic = (
        int(row.get("deploy_trades", 0)) >= int(args.min_deploy_trades)
        and float(row.get("deploy_win_rate", 0.0)) >= float(args.target_win_rate)
        and float(row.get("deploy_total_net_pnl", 0.0)) > 0
        and float(row.get("deploy_worst_day", 0.0)) >= -float(args.daily_loss_limit) - 1e-6
    )
    return {
        "manufacturing_pass": pass_basic,
        "strong_sample_pass": pass_basic and int(row.get("deploy_trades", 0)) >= int(args.strong_min_deploy_trades),
    }


def annotate_vs_baseline(rows: list[dict[str, Any]]) -> None:
    baselines: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        if row["variant"] == "baseline_full_size":
            baselines[scenario_tuple(row)] = row
    for row in rows:
        base = baselines.get(scenario_tuple(row))
        if not base:
            continue
        row["delta_net_vs_baseline"] = round(float(row["deploy_total_net_pnl"]) - float(base["deploy_total_net_pnl"]), 6)
        row["delta_recent_vs_baseline"] = round(float(row["recent_total_net_pnl"]) - float(base["recent_total_net_pnl"]), 6)
        row["delta_win_vs_baseline"] = round(float(row["deploy_win_rate"]) - float(base["deploy_win_rate"]), 6)
        row["delta_dd_vs_baseline"] = round(float(row["deploy_max_drawdown"]) - float(base["deploy_max_drawdown"]), 6)
        row["improves_baseline"] = (
            row["variant"] != "baseline_full_size"
            and bool(row["manufacturing_pass"])
            and float(row["delta_net_vs_baseline"]) > 0
            and float(row["delta_recent_vs_baseline"]) >= 0
            and float(row["delta_win_vs_baseline"]) >= 0
        )


def paired_rows_by_variant(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (row["variant"], float(row["fill_through_cents"]), float(row["exit_adverse_cents"]))
        by_key.setdefault(key, {})[str(row["scenario_label"])] = row
    paired: list[dict[str, Any]] = []
    for (variant, fill, exit_adv), scenarios in by_key.items():
        full = scenarios.get("full")
        part = scenarios.get("part010")
        if not full or not part:
            continue
        min_net = min(float(full["deploy_total_net_pnl"]), float(part["deploy_total_net_pnl"]))
        min_recent = min(float(full["recent_total_net_pnl"]), float(part["recent_total_net_pnl"]))
        min_win = min(float(full["deploy_win_rate"]), float(part["deploy_win_rate"]))
        min_trades = min(int(full["deploy_trades"]), int(part["deploy_trades"]))
        worst_dd = min(float(full["deploy_max_drawdown"]), float(part["deploy_max_drawdown"]))
        paired.append(
            {
                "variant": variant,
                "fill_through_cents": fill,
                "exit_adverse_cents": exit_adv,
                "weak_scale": full["weak_scale"],
                "hard_filter": full["hard_filter"],
                "min_trades": min_trades,
                "min_win_rate": min_win,
                "min_net_pnl": min_net,
                "worst_drawdown": worst_dd,
                "min_recent_net_pnl": min_recent,
                "both_manufacturing_pass": bool(full["manufacturing_pass"]) and bool(part["manufacturing_pass"]),
                "both_strong_sample_pass": bool(full["strong_sample_pass"]) and bool(part["strong_sample_pass"]),
                "both_improve_baseline": bool(full["improves_baseline"]) and bool(part["improves_baseline"]),
                "paired_score": paired_score(min_net, min_recent, worst_dd, min_trades),
            }
        )
    baselines = {
        (float(row["fill_through_cents"]), float(row["exit_adverse_cents"])): row
        for row in paired
        if row["variant"] == "baseline_full_size"
    }
    for row in paired:
        base = baselines.get((float(row["fill_through_cents"]), float(row["exit_adverse_cents"])))
        if not base:
            continue
        row["delta_min_net_vs_baseline"] = round(float(row["min_net_pnl"]) - float(base["min_net_pnl"]), 6)
        row["delta_min_recent_vs_baseline"] = round(float(row["min_recent_net_pnl"]) - float(base["min_recent_net_pnl"]), 6)
        row["delta_worst_dd_vs_baseline"] = round(float(row["worst_drawdown"]) - float(base["worst_drawdown"]), 6)
    return paired


def paired_score(min_net: float, min_recent: float, worst_dd: float, min_trades: int) -> float:
    sample_penalty = max(0, 35 - int(min_trades)) * 50.0
    return round((float(min_net) + 0.5 * float(min_recent) - sample_penalty) / max(abs(float(worst_dd)), 1.0), 6)


def scenario_tuple(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row["scenario_label"]),
        float(row["fill_through_cents"]),
        float(row["entry_participation_pct"]),
        float(row["min_fill_fraction"]),
        float(row["exit_adverse_cents"]),
    )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("improves_baseline", False)),
        bool(row.get("strong_sample_pass", False)),
        float(row.get("delta_net_vs_baseline", 0.0)),
        float(row.get("deploy_total_net_pnl", 0.0)),
    )


def sort_paired_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("both_improve_baseline", False)),
        bool(row.get("both_strong_sample_pass", False)),
        float(row.get("delta_min_net_vs_baseline", 0.0)),
        float(row.get("paired_score", 0.0)),
    )


def safe_scale(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended-Gate Soft Sizing Scan",
        "",
        "## Summary",
        "",
        "- This keeps the same selected order stream and extended prior-after max-runup state.",
        "- Hard gate drops weak-state orders; soft variants only reduce `wf_position_scale` on weak-state days.",
        "- No retraining, no daily best-score quota, and no same-day future RTH selection are added.",
        "",
        "| variant | fill | exit adv | improve | strong | min trades | min win | min net | worst DD | min recent | delta min net | score |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["top_paired_rows"][:24]:
        lines.append(
            f"| `{row['variant']}` | {float(row['fill_through_cents']):.0f}c | "
            f"{float(row['exit_adverse_cents']):.0f}c | {bool(row['both_improve_baseline'])} | "
            f"{bool(row['both_strong_sample_pass'])} | {int(row['min_trades'])} | "
            f"{float(row['min_win_rate']):.1%} | ${float(row['min_net_pnl']):,.2f} | "
            f"${float(row['worst_drawdown']):,.2f} | ${float(row['min_recent_net_pnl']):,.2f} | "
            f"${float(row.get('delta_min_net_vs_baseline', 0.0)):,.2f} | {float(row['paired_score']):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- uses selected orders without retraining: `{summary['audit']['uses_selected_orders_without_retraining']}`",
            f"- only changes weak-state position scale: `{summary['audit']['only_changes_weak_state_position_scale']}`",
            f"- gate threshold uses prior sessions only: `{summary['audit']['gate_threshold_uses_prior_sessions_only']}`",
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
