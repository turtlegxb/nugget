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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_rolling_activation_monitor import MonitorSpec, enrich_monitor_trade, load_orders  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import FillScenario, replay_orders, safe_name  # noqa: E402
from validate_tqqq_monitor_deployment_start import (  # noqa: E402
    DeploymentMode,
    build_summary_row,
    replay_deployment_mode,
)


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_CANDIDATE_DIR = (
    ROOT_DIR
    / "data/research/tqqq_extended_activation_filter_selected_candidates_polygon_refresh_20260627_v1"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_deployment_exit_grid_prefill_20260627_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan exit parameters for the TQQQ deployment-reset rolling monitor candidate."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--label", default="priorafter_lowtime_q20")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--targets", default="0.35,0.40,0.45,0.50,0.55,0.60")
    parser.add_argument("--stops", default="0.45,0.50,0.60,0.70,0.80")
    parser.add_argument("--max-holds", default="10,15,20,30")
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--criterion", default="sum_gt_0")
    parser.add_argument("--deploy-date", default="")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--entry-participation-pct", type=float, default=100.0)
    parser.add_argument("--min-fill-fraction", type=float, default=1.0)
    parser.add_argument("--exit-adverse-cents", type=float, default=3.0)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-deploy-trades", type=int, default=35)
    parser.add_argument("--write-top-trade-files", type=int, default=12)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    deploy_date = args.deploy_date or split_date
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_orders = load_orders(args.candidate_dir / f"{args.label}_orders.csv")
    scenario = FillScenario(
        fill_through_cents=float(args.fill_through_cents),
        entry_participation_pct=float(args.entry_participation_pct),
        min_fill_fraction=float(args.min_fill_fraction),
        exit_adverse_cents=float(args.exit_adverse_cents),
    )
    spec = MonitorSpec(
        window=int(args.window),
        min_history=int(args.window),
        criterion=str(args.criterion),
        warmup_action="block",
    )
    mode = DeploymentMode(
        key="prefill_training_shadow_equity_reset",
        description="Live equity resets at deployment; monitor is prefilled with prior completed shadow trades only.",
        prefill_training_shadow=True,
        process_training_orders=False,
        reset_equity_at_deploy=True,
        warmup_action="block",
    )

    rows: list[dict[str, Any]] = []
    trade_sets: dict[str, list[dict[str, Any]]] = {}
    for target in parse_float_csv(args.targets):
        for stop in parse_float_csv(args.stops):
            for max_hold in parse_int_csv(args.max_holds):
                orders = base_orders.copy()
                orders["wf_target_per_share"] = float(target)
                orders["wf_stop_per_share"] = float(stop)
                orders["wf_max_hold_minutes"] = int(max_hold)

                shadow_trades, shadow_audit = replay_orders(orders, sessions, args, scenario)
                shadow_trades = [
                    enrich_monitor_trade({**trade, "strategy_key": f"{args.label}|shadow_exitgrid|{scenario.key}"})
                    for trade in shadow_trades
                ]
                trades, audit = replay_deployment_mode(
                    orders=orders,
                    sessions=sessions,
                    args=args,
                    scenario=scenario,
                    shadow_trades=shadow_trades,
                    label=args.label,
                    spec=spec,
                    deploy_date=deploy_date,
                    mode=mode,
                )
                row = build_summary_row(
                    args=args,
                    mode_key=mode.key,
                    description=mode.description,
                    trades=trades,
                    audit=audit,
                    deploy_date=deploy_date,
                    recent_start=recent_start,
                    scenario=scenario,
                    shadow_audit=shadow_audit,
                )
                row.update(
                    {
                        "target_per_share": float(target),
                        "stop_per_share": float(stop),
                        "max_hold_minutes": int(max_hold),
                        "risk_reward": round(float(target) / float(stop), 6) if stop else 0.0,
                        "shadow_trades": int(len(shadow_trades)),
                        "shadow_total_net_pnl": round(sum(float(trade["net_pnl"]) for trade in shadow_trades), 6),
                    }
                )
                row["exit_grid_pass"] = (
                    bool(row["deployment_pass"])
                    and float(row["deploy_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6
                )
                key = exit_key(target, stop, max_hold)
                rows.append(row)
                trade_sets[key] = trades

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "deployment_exit_grid_summary.csv"
    summary_json = args.out_dir / "deployment_exit_grid_summary.json"
    report_path = args.out_dir / "deployment_exit_grid_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = exit_key(row["target_per_share"], row["stop_per_share"], row["max_hold_minutes"])
        path = args.out_dir / f"{safe_name(key)}_trades.csv"
        write_rows(path, trade_sets[key])
        trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "candidate_dir": str(args.candidate_dir),
        "label": args.label,
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "deploy_date": deploy_date,
        "recent_start": recent_start.isoformat(),
        "scenario": {
            "fill_through_cents": scenario.fill_through_cents,
            "entry_participation_pct": scenario.entry_participation_pct,
            "min_fill_fraction": scenario.min_fill_fraction,
            "exit_adverse_cents": scenario.exit_adverse_cents,
        },
        "monitor": {"window": spec.window, "criterion": spec.criterion, "warmup_action": spec.warmup_action},
        "rows": len(rows),
        "exit_grid_passes": sum(1 for row in rows if row["exit_grid_pass"]),
        "top_rows": rows[:30],
        "trade_files": trade_files,
        "audit": {
            "entry_signals_are_fixed_from_candidate_orders": True,
            "shadow_trades_are_recomputed_for_each_exit_grid": True,
            "deployment_equity_resets_to_initial_capital": True,
            "monitor_prefill_uses_only_pre_deploy_shadow_trades": True,
            "current_signal_uses_only_shadow_trades_exited_before_signal": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def exit_key(target: Any, stop: Any, max_hold: Any) -> str:
    return f"target{float(target):.2f}_stop{float(stop):.2f}_hold{int(max_hold)}"


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def parse_int_csv(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    dd = abs(float(row["deploy_max_drawdown"]))
    score = float(row["deploy_total_net_pnl"]) / max(dd, 1.0)
    return (
        bool(row["exit_grid_pass"]),
        int(row["deploy_trades"]) >= 35,
        score,
        float(row["deploy_total_net_pnl"]),
        float(row["deploy_win_rate"]),
        float(row["recent_total_net_pnl"]),
        -dd,
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Deployment Exit Grid",
        "",
        "## Summary",
        "",
        f"- label: `{summary['label']}`",
        f"- split date: `{summary['split_date']}`; deploy date: `{summary['deploy_date']}`",
        f"- scenario: fill-through {summary['scenario']['fill_through_cents']}c, participation {summary['scenario']['entry_participation_pct']}%, min fill {summary['scenario']['min_fill_fraction']}, exit adverse {summary['scenario']['exit_adverse_cents']}c",
        f"- rows: {summary['rows']}; passes: {summary['exit_grid_passes']}",
        "",
        "| rank | pass | target | stop | hold | trades | win | net | max DD | worst day | recent net | allowed | blocked |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary["top_rows"][:25], start=1):
        lines.append(
            f"| {idx} | {row['exit_grid_pass']} | {row['target_per_share']:.2f} | {row['stop_per_share']:.2f} | "
            f"{row['max_hold_minutes']} | {row['deploy_trades']} | {row['deploy_win_rate']:.1%} | "
            f"${row['deploy_total_net_pnl']:,.2f} | ${row['deploy_max_drawdown']:,.2f} | "
            f"${row['deploy_worst_day']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"{row.get('monitor_allowed_orders', 0)} | {row.get('monitor_blocked_orders', 0)} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Entry orders are fixed; only stop, target, and max-hold fields are changed.",
            "- Shadow trades are recomputed for each exit grid, so the rolling monitor sees the correct exit-specific history.",
            "- Deployment uses equity reset with prefilled pre-deploy shadow history.",
            "- No current order can see a shadow trade that exits after the current signal.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
