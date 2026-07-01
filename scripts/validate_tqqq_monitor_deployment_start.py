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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_rolling_activation_monitor import (  # noqa: E402
    MonitorSpec,
    enrich_monitor_trade,
    load_orders,
    monitor_decision,
    replay_with_monitor,
    timestamp_value,
)
from stress_tqqq_limit_fill_manufacturing import FillScenario, replay_orders, simulate_order  # noqa: E402


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_CANDIDATE_DIR = (
    ROOT_DIR
    / "data/research/tqqq_extended_activation_filter_selected_candidates_polygon_refresh_20260627_v1"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_monitor_deployment_start_validation_20260627_v1"


@dataclass(frozen=True)
class DeploymentMode:
    key: str
    description: str
    prefill_training_shadow: bool
    process_training_orders: bool
    reset_equity_at_deploy: bool
    warmup_action: str


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate rolling-monitor deployment start policies for TQQQ candidates."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--label", default="priorafter_lowtime_q20")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--criterion", default="sum_gt_0")
    parser.add_argument("--deploy-date", default="", help="Defaults to the existing validation split date.")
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
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    deploy_date = args.deploy_date or split_date
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders(args.candidate_dir / f"{args.label}_orders.csv")
    scenario = FillScenario(
        fill_through_cents=float(args.fill_through_cents),
        entry_participation_pct=float(args.entry_participation_pct),
        min_fill_fraction=float(args.min_fill_fraction),
        exit_adverse_cents=float(args.exit_adverse_cents),
    )
    shadow_trades, shadow_audit = replay_orders(orders, sessions, args, scenario)
    shadow_trades = [enrich_monitor_trade({**trade, "strategy_key": f"{args.label}|shadow|{scenario.key}"}) for trade in shadow_trades]

    base_spec = MonitorSpec(
        window=int(args.window),
        min_history=int(args.window),
        criterion=str(args.criterion),
        warmup_action="block",
    )
    continuous_trades, continuous_audit = replay_with_monitor(
        orders=orders,
        sessions=sessions,
        args=args,
        scenario=scenario,
        shadow_trades=shadow_trades,
        label=args.label,
        spec=base_spec,
    )
    continuous_deploy_trades = [
        {**trade, "deployment_mode": "historical_continuous_equity_carry"}
        for trade in continuous_trades
        if str(trade["session_date"]) >= deploy_date
    ]

    modes = [
        DeploymentMode(
            key="prefill_training_shadow_equity_reset",
            description="At deployment date, start live equity at initial capital but prefill the monitor with prior completed shadow trades.",
            prefill_training_shadow=True,
            process_training_orders=False,
            reset_equity_at_deploy=True,
            warmup_action="block",
        ),
        DeploymentMode(
            key="empty_shadow_warmupblock_equity_reset",
            description="At deployment date, start live equity and monitor history empty; block live trades until enough new shadow history exists.",
            prefill_training_shadow=False,
            process_training_orders=False,
            reset_equity_at_deploy=True,
            warmup_action="block",
        ),
        DeploymentMode(
            key="empty_shadow_warmupallow_equity_reset",
            description="At deployment date, start live equity and monitor history empty; allow trades during warmup.",
            prefill_training_shadow=False,
            process_training_orders=False,
            reset_equity_at_deploy=True,
            warmup_action="allow",
        ),
    ]

    rows: list[dict[str, Any]] = []
    trade_files: dict[str, str] = {}

    continuous_row = build_summary_row(
        args=args,
        mode_key="historical_continuous_equity_carry",
        description=(
            "Original continuous replay: monitor and live equity both run from the first historical order; "
            "deployment metrics are the subset after deploy_date."
        ),
        trades=continuous_deploy_trades,
        audit=continuous_audit,
        deploy_date=deploy_date,
        recent_start=recent_start,
        scenario=scenario,
        shadow_audit=shadow_audit,
    )
    rows.append(continuous_row)
    path = args.out_dir / "historical_continuous_equity_carry_trades.csv"
    write_rows(path, continuous_deploy_trades)
    trade_files["historical_continuous_equity_carry"] = str(path)

    for mode in modes:
        spec = MonitorSpec(
            window=int(args.window),
            min_history=int(args.window),
            criterion=str(args.criterion),
            warmup_action=mode.warmup_action,
        )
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
        rows.append(row)
        path = args.out_dir / f"{mode.key}_trades.csv"
        write_rows(path, trades)
        trade_files[mode.key] = str(path)

    rows.sort(key=summary_sort_key, reverse=True)
    summary_csv = args.out_dir / "deployment_start_validation_summary.csv"
    summary_json = args.out_dir / "deployment_start_validation_summary.json"
    report_path = args.out_dir / "deployment_start_validation_report.md"
    write_rows(summary_csv, rows)

    summary = {
        "data": str(args.data),
        "candidate_dir": str(args.candidate_dir),
        "label": args.label,
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "deploy_date": deploy_date,
        "recent_start": recent_start.isoformat(),
        "monitor": {
            "window": int(args.window),
            "criterion": str(args.criterion),
        },
        "scenario": {
            "fill_through_cents": scenario.fill_through_cents,
            "entry_participation_pct": scenario.entry_participation_pct,
            "min_fill_fraction": scenario.min_fill_fraction,
            "exit_adverse_cents": scenario.exit_adverse_cents,
        },
        "audit": {
            "current_signal_uses_only_shadow_trades_exited_before_signal": True,
            "deployment_equity_reset_modes_start_from_initial_capital": True,
            "prefill_mode_uses_only_shadow_trades_before_deploy_date": True,
            "empty_ledger_modes_discard_pre_deploy_shadow_history": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "shadow_audit": shadow_audit,
        "rows": rows,
        "trade_files": trade_files,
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


def replay_deployment_mode(
    *,
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
    scenario: FillScenario,
    shadow_trades: list[dict[str, Any]],
    label: str,
    spec: MonitorSpec,
    deploy_date: str,
    mode: DeploymentMode,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    shadow_sorted = sorted(shadow_trades, key=lambda row: timestamp_value(row.get("exit_time", "")))
    eligible_shadow: list[dict[str, Any]] = []
    shadow_index = 0
    if mode.prefill_training_shadow:
        while shadow_index < len(shadow_sorted) and str(shadow_sorted[shadow_index].get("session_date", "")) < deploy_date:
            eligible_shadow.append(shadow_sorted[shadow_index])
            shadow_index += 1
    else:
        while shadow_index < len(shadow_sorted) and str(shadow_sorted[shadow_index].get("session_date", "")) < deploy_date:
            shadow_index += 1

    start_orders = orders if mode.process_training_orders else orders[orders["session_date"] >= deploy_date].copy()
    equity = float(args.initial_capital)
    attempted = 0
    monitor_allowed = 0
    monitor_blocked = 0
    warmup_allowed = 0
    warmup_blocked = 0
    filled_orders = 0
    missed_no_touch = 0
    missed_after_touch = 0
    skipped_liquidity = 0
    blocked_overlap = 0
    partial_fills = 0
    desired_total = 0
    filled_total = 0
    fill_volume_total = 0.0
    trade_through_fills = 0
    initial_shadow_history = len(eligible_shadow)

    for session_date, group in start_orders.groupby("session_date", sort=True):
        if session_date not in sessions:
            continue
        session = sessions[session_date]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        for order in group.to_dict("records"):
            if daily_count >= int(args.max_trades_per_day) or daily_net <= -float(args.daily_loss_limit):
                break
            attempted += 1
            signal_time = timestamp_value(order.get("signal_time", ""))
            while shadow_index < len(shadow_sorted) and timestamp_value(shadow_sorted[shadow_index].get("exit_time", "")) < signal_time:
                eligible_shadow.append(shadow_sorted[shadow_index])
                shadow_index += 1

            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                blocked_overlap += 1
                continue

            decision = monitor_decision(eligible_shadow, spec)
            if decision["warmup"] and decision["allowed"]:
                warmup_allowed += 1
            elif decision["warmup"]:
                warmup_blocked += 1
            if not decision["allowed"]:
                monitor_blocked += 1
                continue
            monitor_allowed += 1

            result = simulate_order(session, order, args, scenario, equity, daily_net, rng=None)
            if result["status"] == "missed_no_touch":
                missed_no_touch += 1
                continue
            if result["status"] == "missed_after_touch":
                missed_after_touch += 1
                continue
            if result["status"] == "skipped_liquidity":
                skipped_liquidity += 1
                desired_total += int(result["desired_shares"])
                filled_total += int(result["filled_shares"])
                fill_volume_total += float(result["fill_bar_volume"])
                continue

            trade = dict(result["trade"])
            trade["strategy_key"] = f"{label}|deploy|{mode.key}|{spec.key}|{scenario.key}"
            trade["deployment_mode"] = mode.key
            trade["monitor_key"] = spec.key
            trade["monitor_window"] = spec.window
            trade["monitor_min_history"] = spec.min_history
            trade["monitor_criterion"] = spec.criterion
            trade["monitor_warmup_action"] = spec.warmup_action
            trade["monitor_history_count"] = decision["history_count"]
            trade["monitor_history_net_per_share_sum"] = decision["sum_net_per_share"]
            trade["monitor_history_avg_net_per_share"] = decision["avg_net_per_share"]
            trade["monitor_history_win_rate"] = decision["win_rate"]
            trade = enrich_monitor_trade(trade)
            filled_orders += 1
            desired_total += int(trade["desired_shares"])
            filled_total += int(trade["shares"])
            fill_volume_total += float(trade["fill_bar_volume"])
            if int(trade["shares"]) < int(trade["desired_shares"]):
                partial_fills += 1
            trade_through_fills += 1
            trades.append(trade)
            equity = float(trade["equity_after"])
            daily_net += float(trade["net_pnl"])
            daily_count += 1
            last_exit = int(trade["exit_index"])

    avg_fill_fraction = filled_total / desired_total if desired_total else 0.0
    avg_participation_used = filled_total / fill_volume_total if fill_volume_total else 0.0
    return trades, {
        "attempted_orders": attempted,
        "monitor_allowed_orders": monitor_allowed,
        "monitor_blocked_orders": monitor_blocked,
        "warmup_allowed_orders": warmup_allowed,
        "warmup_blocked_orders": warmup_blocked,
        "initial_shadow_history": initial_shadow_history,
        "filled_orders": filled_orders,
        "trade_through_fill_orders": trade_through_fills,
        "missed_no_touch_orders": missed_no_touch,
        "missed_after_touch_orders": missed_after_touch,
        "skipped_liquidity_orders": skipped_liquidity,
        "blocked_overlap_orders": blocked_overlap,
        "partial_fill_orders": partial_fills,
        "desired_shares_total": desired_total,
        "filled_shares_total": filled_total,
        "avg_fill_fraction": round(avg_fill_fraction, 6),
        "avg_fill_bar_participation_used": round(avg_participation_used, 6),
    }


def build_summary_row(
    *,
    args: argparse.Namespace,
    mode_key: str,
    description: str,
    trades: list[dict[str, Any]],
    audit: dict[str, Any],
    deploy_date: str,
    recent_start: date,
    scenario: FillScenario,
    shadow_audit: dict[str, Any],
) -> dict[str, Any]:
    deploy_metrics = summarize_rows_rebased(trades, args.initial_capital)
    recent_metrics = summarize_rows_rebased(
        [trade for trade in trades if date.fromisoformat(str(trade["session_date"])) >= recent_start],
        args.initial_capital,
    )
    first_trade_date = min((str(trade["session_date"]) for trade in trades), default="")
    last_trade_date = max((str(trade["session_date"]) for trade in trades), default="")
    row = {
        "deployment_mode": mode_key,
        "description": description,
        "deploy_date": deploy_date,
        "scenario_key": scenario.key,
        "shadow_filled_orders": int(shadow_audit.get("filled_orders", 0)),
        **audit,
        **prefix_metrics(deploy_metrics, "deploy"),
        **prefix_metrics(recent_metrics, "recent"),
        "first_trade_date": first_trade_date,
        "last_trade_date": last_trade_date,
    }
    row["deployment_pass"] = (
        int(row["deploy_trades"]) >= int(args.min_deploy_trades)
        and float(row["deploy_win_rate"]) >= float(args.target_win_rate)
        and float(row["deploy_total_net_pnl"]) > 0.0
        and float(row["recent_total_net_pnl"]) > 0.0
    )
    return row


def summarize_rows_rebased(rows: list[dict[str, Any]], initial_capital: float) -> dict[str, Any]:
    if not rows:
        return empty_metrics()
    sorted_rows = sorted(rows, key=lambda row: timestamp_value(row.get("entry_time", row.get("signal_time", ""))))
    pnl = [float(row["net_pnl"]) for row in sorted_rows]
    net_per_share = [float(row["net_per_share"]) for row in sorted_rows]
    wins = [value for value in pnl if value > 0]
    losses = [value for value in pnl if value <= 0]
    gross_profit = sum(wins)
    gross_loss = -sum(losses)
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = -sum(losses) / len(losses) if losses else 0.0
    daily: dict[str, float] = defaultdict(float)
    equity = initial_capital
    peak = initial_capital
    max_drawdown = 0.0
    for row in sorted_rows:
        daily[str(row["session_date"])] += float(row["net_pnl"])
        equity += float(row["net_pnl"])
        peak = max(peak, equity)
        max_drawdown = min(max_drawdown, equity - peak)
    outcomes = Counter(str(row["outcome"]) for row in sorted_rows)
    partial = sum(1 for row in sorted_rows if int(row["shares"]) < int(row["desired_shares"]))
    return {
        "trades": len(sorted_rows),
        "win_rate": len(wins) / len(sorted_rows),
        "avg_net_per_share": sum(net_per_share) / len(net_per_share),
        "total_net_pnl": sum(pnl),
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else (999999.0 if wins else 0.0),
        "payoff_ratio": avg_win / avg_loss if avg_loss else (999999.0 if wins else 0.0),
        "max_drawdown": max_drawdown,
        "worst_day": min([0.0, *daily.values()]),
        "avg_shares": sum(int(row["shares"]) for row in sorted_rows) / len(sorted_rows),
        "avg_fill_fraction": sum(float(row["fill_fraction"]) for row in sorted_rows) / len(sorted_rows),
        "partial_fill_pct": partial / len(sorted_rows),
        "target_exit_pct": outcomes.get("target", 0) / len(sorted_rows),
        "stop_exit_pct": (
            outcomes.get("stop", 0) + outcomes.get("stop_gap_open", 0) + outcomes.get("ambiguous_stop", 0)
        )
        / len(sorted_rows),
        "time_exit_pct": outcomes.get("time_exit", 0) / len(sorted_rows),
    }


def empty_metrics() -> dict[str, Any]:
    return {
        "trades": 0,
        "win_rate": 0.0,
        "avg_net_per_share": 0.0,
        "total_net_pnl": 0.0,
        "profit_factor": 0.0,
        "payoff_ratio": 0.0,
        "max_drawdown": 0.0,
        "worst_day": 0.0,
        "avg_shares": 0.0,
        "avg_fill_fraction": 0.0,
        "partial_fill_pct": 0.0,
        "target_exit_pct": 0.0,
        "stop_exit_pct": 0.0,
        "time_exit_pct": 0.0,
    }


def prefix_metrics(metrics: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def summary_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["deployment_pass"]),
        float(row["deploy_win_rate"]),
        float(row["deploy_total_net_pnl"]),
        int(row["deploy_trades"]),
        -abs(float(row["deploy_max_drawdown"])),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Monitor Deployment Start Validation",
        "",
        "## Summary",
        "",
        f"- label: `{summary['label']}`",
        f"- split date: `{summary['split_date']}`; deploy date: `{summary['deploy_date']}`",
        f"- monitor: window {summary['monitor']['window']}, criterion `{summary['monitor']['criterion']}`",
        f"- scenario: fill-through {summary['scenario']['fill_through_cents']}c, participation {summary['scenario']['entry_participation_pct']}%, min fill {summary['scenario']['min_fill_fraction']}, exit adverse {summary['scenario']['exit_adverse_cents']}c",
        "",
        "| pass | mode | deploy trades | win | net | max DD | worst day | recent trades | recent net | allowed | blocked | warmup blocked | initial shadow |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        lines.append(
            f"| {row['deployment_pass']} | `{row['deployment_mode']}` | {row['deploy_trades']} | "
            f"{row['deploy_win_rate']:.1%} | ${row['deploy_total_net_pnl']:,.2f} | "
            f"${row['deploy_max_drawdown']:,.2f} | ${row['deploy_worst_day']:,.2f} | "
            f"{row['recent_trades']} | ${row['recent_total_net_pnl']:,.2f} | "
            f"{row.get('monitor_allowed_orders', 0)} | {row.get('monitor_blocked_orders', 0)} | "
            f"{row.get('warmup_blocked_orders', 0)} | {row.get('initial_shadow_history', '')} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- `historical_continuous_equity_carry` is the old comparison baseline: live equity and monitor history start at the first historical order.",
            "- `prefill_training_shadow_equity_reset` starts deploy equity at initial capital but lets the monitor see only shadow trades completed before deployment plus later completed shadow trades.",
            "- `empty_shadow_warmupblock_equity_reset` starts both live equity and monitor history empty at deployment and blocks orders until enough new shadow history exists.",
            "- `empty_shadow_warmupallow_equity_reset` starts empty but trades during warmup.",
            "- All monitor decisions use only shadow trades whose `exit_time` is before the current order's `signal_time`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
