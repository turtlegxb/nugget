from __future__ import annotations

import argparse
import json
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

from build_tqqq_live_paper_decision_ledger import (  # noqa: E402
    BranchSpec,
    build_branch_ledger,
    build_gate_flags,
)
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_rolling_activation_monitor import MonitorSpec, load_orders  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import FillScenario, parse_float_csv  # noqa: E402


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
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_gate_deployment_manufacturing_stress_20260627_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Stress current TQQQ live-paper branches, especially the extended prior-after "
            "max-runup gate, across limit-fill and adverse-exit manufacturing assumptions."
        )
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
    parser.add_argument("--fill-through-cents", default="1,2,3,5")
    parser.add_argument("--exit-adverse-cents", default="0,3,5")
    parser.add_argument("--participation-scenarios", default="full,part010")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-deploy-trades", type=int, default=30)
    parser.add_argument("--strong-min-deploy-trades", type=int, default=35)
    parser.add_argument("--write-key-trade-files", type=int, default=0)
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
    monitor_spec = MonitorSpec(
        window=int(args.window),
        min_history=int(args.window),
        criterion=str(args.criterion),
        warmup_action="block",
    )
    branches = current_branches()
    gate_flags = build_gate_flags(args, session_dates, branches)
    scenarios = build_scenarios(args)

    rows: list[dict[str, Any]] = []
    trade_files: dict[str, str] = {}
    for scenario_label, scenario in scenarios:
        for branch in branches:
            _ledger, trades, summary = build_branch_ledger(
                branch=branch,
                base_orders=base_orders,
                sessions=sessions,
                args=args,
                scenario=scenario,
                monitor_spec=monitor_spec,
                deploy_date=deploy_date,
                recent_start=recent_start,
                gate_pass_by_date=gate_flags[branch.gate_name],
            )
            row = {
                "scenario_label": scenario_label,
                "scenario_key": scenario.key,
                "fill_through_cents": scenario.fill_through_cents,
                "entry_participation_pct": scenario.entry_participation_pct,
                "min_fill_fraction": scenario.min_fill_fraction,
                "exit_adverse_cents": scenario.exit_adverse_cents,
                **summary,
            }
            row.update(pass_flags(row, args))
            rows.append(row)
            if should_write_trade_file(args, scenario, branch):
                path = args.out_dir / f"{safe_name(branch.label)}_{safe_name(scenario.key)}_trades.csv"
                write_rows(path, trades)
                trade_files[f"{branch.label}|{scenario.key}"] = str(path)

    annotate_vs_baseline(rows)
    paired_rows = paired_branch_rows(rows)
    rows.sort(key=sort_rows, reverse=True)
    paired_rows.sort(key=sort_paired_rows, reverse=True)

    summary_csv = args.out_dir / "extended_gate_deployment_manufacturing_stress_summary.csv"
    paired_csv = args.out_dir / "extended_gate_deployment_manufacturing_stress_paired.csv"
    summary_json = args.out_dir / "extended_gate_deployment_manufacturing_stress_summary.json"
    report_path = args.out_dir / "extended_gate_deployment_manufacturing_stress_report.md"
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
        "scenarios": len(scenarios),
        "branches": [branch.label for branch in branches],
        "rows": len(rows),
        "paired_rows": len(paired_rows),
        "audit": {
            "uses_selected_orders_without_retraining": True,
            "gate_thresholds_use_prior_sessions_only": True,
            "prior_after_features_shifted_to_next_decision_day": True,
            "monitor_prefill_uses_only_pre_deploy_shadow_trades": True,
            "limit_only_entries": True,
            "fill_search_starts_signal_index_plus_one": True,
            "deployment_equity_resets_to_initial_capital": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "key_rows": key_rows(rows),
        "top_paired_rows": paired_rows[:30],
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


def current_branches() -> list[BranchSpec]:
    return [
        BranchSpec("conservative_baseline_045_060_20", 0.45, 0.60, 20),
        BranchSpec("exit_challenger_040_080_15", 0.40, 0.80, 15),
        BranchSpec("regime_challenger_qpos_low_q80", 0.45, 0.60, 20, "qqq_prior_rth_close_pos", "low", 0.80),
        BranchSpec(
            "extended_gate_challenger_qqq_priorafter_runup_q35",
            0.45,
            0.60,
            20,
            "qqq_path_prior_after_max_runup_pct",
            "high",
            0.35,
        ),
    ]


def build_scenarios(args: argparse.Namespace) -> list[tuple[str, FillScenario]]:
    selected = {item.strip().lower() for item in str(args.participation_scenarios).split(",") if item.strip()}
    scenarios: list[tuple[str, FillScenario]] = []
    for fill in parse_float_csv(args.fill_through_cents):
        for exit_adv in parse_float_csv(args.exit_adverse_cents):
            if "full" in selected:
                scenarios.append(
                    (
                        "full",
                        FillScenario(
                            fill_through_cents=fill,
                            entry_participation_pct=100.0,
                            min_fill_fraction=1.0,
                            exit_adverse_cents=exit_adv,
                        ),
                    )
                )
            if "part010" in selected:
                scenarios.append(
                    (
                        "part010",
                        FillScenario(
                            fill_through_cents=fill,
                            entry_participation_pct=0.10,
                            min_fill_fraction=0.25,
                            exit_adverse_cents=exit_adv,
                        ),
                    )
                )
    if not scenarios:
        raise ValueError("No participation scenarios selected.")
    return scenarios


def pass_flags(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    deploy_trades = int(row.get("deploy_trades", 0))
    deploy_win = float(row.get("deploy_win_rate", 0.0))
    deploy_net = float(row.get("deploy_total_net_pnl", 0.0))
    deploy_worst_day = float(row.get("deploy_worst_day", 0.0))
    recent_net = float(row.get("recent_total_net_pnl", 0.0))
    pass_basic = (
        deploy_trades >= int(args.min_deploy_trades)
        and deploy_win >= float(args.target_win_rate)
        and deploy_net > 0
        and deploy_worst_day >= -float(args.daily_loss_limit) - 1e-6
    )
    return {
        "manufacturing_pass": pass_basic,
        "strong_sample_pass": pass_basic and deploy_trades >= int(args.strong_min_deploy_trades),
        "recent_nonnegative": recent_net >= 0,
    }


def annotate_vs_baseline(rows: list[dict[str, Any]]) -> None:
    baseline_by_scenario: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        if row["branch_label"] == "conservative_baseline_045_060_20":
            baseline_by_scenario[scenario_tuple(row)] = row
    for row in rows:
        base = baseline_by_scenario.get(scenario_tuple(row))
        if not base:
            row["delta_vs_baseline_net_pnl"] = 0.0
            row["delta_vs_baseline_win_rate"] = 0.0
            row["delta_vs_baseline_recent_net_pnl"] = 0.0
            row["delta_vs_baseline_max_drawdown"] = 0.0
            row["improves_baseline"] = False
            continue
        row["delta_vs_baseline_net_pnl"] = round(
            float(row["deploy_total_net_pnl"]) - float(base["deploy_total_net_pnl"]), 6
        )
        row["delta_vs_baseline_win_rate"] = round(float(row["deploy_win_rate"]) - float(base["deploy_win_rate"]), 6)
        row["delta_vs_baseline_recent_net_pnl"] = round(
            float(row["recent_total_net_pnl"]) - float(base["recent_total_net_pnl"]), 6
        )
        row["delta_vs_baseline_max_drawdown"] = round(
            float(row["deploy_max_drawdown"]) - float(base["deploy_max_drawdown"]), 6
        )
        row["improves_baseline"] = (
            row["branch_label"] != "conservative_baseline_045_060_20"
            and bool(row["manufacturing_pass"])
            and float(row["delta_vs_baseline_net_pnl"]) > 0
            and float(row["delta_vs_baseline_win_rate"]) >= 0
            and float(row["delta_vs_baseline_recent_net_pnl"]) >= 0
        )


def paired_branch_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["branch_label"],
            float(row["fill_through_cents"]),
            float(row["exit_adverse_cents"]),
        )
        by_key.setdefault(key, {})[str(row["scenario_label"])] = row
    paired: list[dict[str, Any]] = []
    for (branch_label, fill, exit_adv), scenarios in by_key.items():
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
                "branch_label": branch_label,
                "fill_through_cents": fill,
                "exit_adverse_cents": exit_adv,
                "full_trades": int(full["deploy_trades"]),
                "full_win_rate": float(full["deploy_win_rate"]),
                "full_net_pnl": float(full["deploy_total_net_pnl"]),
                "full_recent_net_pnl": float(full["recent_total_net_pnl"]),
                "full_max_drawdown": float(full["deploy_max_drawdown"]),
                "full_improves_baseline": bool(full["improves_baseline"]),
                "part010_trades": int(part["deploy_trades"]),
                "part010_win_rate": float(part["deploy_win_rate"]),
                "part010_net_pnl": float(part["deploy_total_net_pnl"]),
                "part010_recent_net_pnl": float(part["recent_total_net_pnl"]),
                "part010_max_drawdown": float(part["deploy_max_drawdown"]),
                "part010_improves_baseline": bool(part["improves_baseline"]),
                "min_trades": min_trades,
                "min_win_rate": min_win,
                "min_net_pnl": min_net,
                "min_recent_net_pnl": min_recent,
                "worst_drawdown": worst_dd,
                "both_manufacturing_pass": bool(full["manufacturing_pass"]) and bool(part["manufacturing_pass"]),
                "both_strong_sample_pass": bool(full["strong_sample_pass"]) and bool(part["strong_sample_pass"]),
                "both_improve_baseline": bool(full["improves_baseline"]) and bool(part["improves_baseline"]),
                "paired_score": paired_score(min_net, min_recent, worst_dd, min_trades),
            }
        )
    baseline_by_stress = {
        (float(row["fill_through_cents"]), float(row["exit_adverse_cents"])): row
        for row in paired
        if row["branch_label"] == "conservative_baseline_045_060_20"
    }
    for row in paired:
        base = baseline_by_stress.get((float(row["fill_through_cents"]), float(row["exit_adverse_cents"])))
        if not base:
            row["delta_paired_min_net_vs_baseline"] = 0.0
            row["delta_paired_min_recent_vs_baseline"] = 0.0
            row["delta_paired_worst_dd_vs_baseline"] = 0.0
            continue
        row["delta_paired_min_net_vs_baseline"] = round(float(row["min_net_pnl"]) - float(base["min_net_pnl"]), 6)
        row["delta_paired_min_recent_vs_baseline"] = round(
            float(row["min_recent_net_pnl"]) - float(base["min_recent_net_pnl"]), 6
        )
        row["delta_paired_worst_dd_vs_baseline"] = round(
            float(row["worst_drawdown"]) - float(base["worst_drawdown"]), 6
        )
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


def key_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wanted: list[dict[str, Any]] = []
    branches = {
        "conservative_baseline_045_060_20",
        "extended_gate_challenger_qqq_priorafter_runup_q35",
    }
    for row in rows:
        if row["branch_label"] not in branches:
            continue
        if str(row["scenario_label"]) != "full":
            continue
        if float(row["exit_adverse_cents"]) not in {3.0, 5.0}:
            continue
        wanted.append(row)
    return sorted(
        wanted,
        key=lambda row: (
            float(row["exit_adverse_cents"]),
            float(row["fill_through_cents"]),
            str(row["branch_label"]),
        ),
    )


def should_write_trade_file(args: argparse.Namespace, scenario: FillScenario, branch: BranchSpec) -> bool:
    if int(args.write_key_trade_files) <= 0:
        return False
    if branch.label not in {"conservative_baseline_045_060_20", "extended_gate_challenger_qqq_priorafter_runup_q35"}:
        return False
    return (
        float(scenario.entry_participation_pct) == 100.0
        and float(scenario.min_fill_fraction) == 1.0
        and float(scenario.exit_adverse_cents) in {3.0, 5.0}
        and float(scenario.fill_through_cents) in {3.0, 5.0}
    )


def sort_rows(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("improves_baseline", False)),
        bool(row.get("strong_sample_pass", False)),
        bool(row.get("manufacturing_pass", False)),
        float(row.get("delta_vs_baseline_net_pnl", 0.0)),
        float(row.get("deploy_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
    )


def sort_paired_rows(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("both_improve_baseline", False)),
        bool(row.get("both_strong_sample_pass", False)),
        bool(row.get("both_manufacturing_pass", False)),
        float(row.get("delta_paired_min_net_vs_baseline", 0.0)),
        float(row.get("paired_score", 0.0)),
        float(row.get("min_net_pnl", 0.0)),
    )


def safe_name(value: str) -> str:
    return (
        str(value)
        .replace("|", "_")
        .replace("/", "_")
        .replace(" ", "_")
        .replace(".", "p")
        .replace("-", "m")
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended-Gate Deployment Manufacturing Stress",
        "",
        "## Conclusion",
        "",
        "- This keeps the selected order stream, monitor, deployment reset, and extended gate fixed.",
        "- It changes only limit-fill trade-through, participation cap, and adverse-exit assumptions.",
        "- The aim is to find where the paper edge stops being manufacturable.",
        "",
        "## Top Paired Rows",
        "",
        "| branch | fill | exit adv | both improve | strong | min trades | min win | min net | worst DD | min recent | delta min net | score |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["top_paired_rows"][:20]:
        lines.append(
            f"| `{row['branch_label']}` | {float(row['fill_through_cents']):.0f}c | "
            f"{float(row['exit_adverse_cents']):.0f}c | {bool(row['both_improve_baseline'])} | "
            f"{bool(row['both_strong_sample_pass'])} | {int(row['min_trades'])} | "
            f"{float(row['min_win_rate']):.1%} | ${float(row['min_net_pnl']):,.2f} | "
            f"${float(row['worst_drawdown']):,.2f} | ${float(row['min_recent_net_pnl']):,.2f} | "
            f"${float(row['delta_paired_min_net_vs_baseline']):,.2f} | {float(row['paired_score']):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Key Full-Fill Rows",
            "",
            "| branch | fill | exit adv | trades | win | net | DD | recent | delta net | delta recent | pass |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["key_rows"]:
        lines.append(
            f"| `{row['branch_label']}` | {float(row['fill_through_cents']):.0f}c | "
            f"{float(row['exit_adverse_cents']):.0f}c | {int(row['deploy_trades'])} | "
            f"{float(row['deploy_win_rate']):.1%} | ${float(row['deploy_total_net_pnl']):,.2f} | "
            f"${float(row['deploy_max_drawdown']):,.2f} | ${float(row['recent_total_net_pnl']):,.2f} | "
            f"${float(row['delta_vs_baseline_net_pnl']):,.2f} | "
            f"${float(row['delta_vs_baseline_recent_net_pnl']):,.2f} | {bool(row['manufacturing_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- selected orders reused without retraining: `{summary['audit']['uses_selected_orders_without_retraining']}`",
            f"- gate thresholds use prior sessions only: `{summary['audit']['gate_thresholds_use_prior_sessions_only']}`",
            f"- prior-after features shifted to next decision day: `{summary['audit']['prior_after_features_shifted_to_next_decision_day']}`",
            f"- monitor prefilled only with pre-deploy shadow trades: `{summary['audit']['monitor_prefill_uses_only_pre_deploy_shadow_trades']}`",
            f"- limit-only entries: `{summary['audit']['limit_only_entries']}`",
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
