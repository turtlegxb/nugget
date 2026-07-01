from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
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
from mine_tqqq_scalps import Trade, to_native, validation_split_date, write_rows  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_exit_stress"
DEFAULT_TOUCH_TRADES = (
    ROOT_DIR / "data/research/tqqq_limit_entry_execution/tqqq_limit_close_touch_ttl3_enriched_trades.csv"
)
DEFAULT_THROUGH_TRADES = (
    ROOT_DIR / "data/research/tqqq_limit_entry_execution/tqqq_limit_close_through_0p01_ttl3_enriched_trades.csv"
)

OUTCOME_GROUPS: dict[str, set[str]] = {
    "none": set(),
    "all": {"target", "stop", "profit_checkpoint_exit", "time_exit", "stop_gap_open", "ambiguous_stop"},
    "target": {"target"},
    "stop": {"stop", "stop_gap_open", "ambiguous_stop"},
    "checkpoint": {"profit_checkpoint_exit"},
    "time": {"time_exit"},
    "profit_realization": {"target", "profit_checkpoint_exit", "time_exit"},
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stress fixed TQQQ limit-entry trades with exit-side adverse fills."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--touch-trades", type=Path, default=DEFAULT_TOUCH_TRADES)
    parser.add_argument("--through-trades", type=Path, default=DEFAULT_THROUGH_TRADES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--adverse-cents", default="0,0.01,0.02,0.03")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    adverse_values = parse_float_csv(args.adverse_cents)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inputs = [
        ("close_touch_ttl3", args.touch_trades),
        ("close_through_0p01_ttl3", args.through_trades),
    ]
    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[Trade]] = {}
    for entry_case, path in inputs:
        base = pd.read_csv(path, parse_dates=["entry_time", "exit_time"])
        base = base.sort_values(["session_date", "entry_time"]).reset_index(drop=True)
        for outcome_group, outcomes in OUTCOME_GROUPS.items():
            for adverse in adverse_values:
                if outcome_group == "none" and adverse != 0:
                    continue
                if outcome_group != "none" and adverse == 0:
                    continue
                scenario = f"{outcome_group}_exit_adv_{adverse:.2f}"
                trades = stress_trades(base, args, scenario, outcomes, adverse)
                metrics = summarize(trades, split_date, recent_start)
                row = {
                    "entry_case": entry_case,
                    "scenario": scenario,
                    "outcome_group": outcome_group,
                    "adverse_per_share": adverse,
                    "source_trades": len(base),
                    **flatten_metrics(metrics),
                }
                row.update(goal_checks(row))
                rows.append(row)
                trades_by_key[f"{entry_case}|{scenario}"] = trades

    rows.sort(key=sort_key, reverse=True)
    summary_path = args.out_dir / "exit_stress_summary.csv"
    write_rows(summary_path, rows)
    export_key_scenarios(args.out_dir, trades_by_key)
    report_path = args.out_dir / "exit_stress_report.md"
    write_report(report_path, args, rows, split_date, recent_start)
    summary = {
        "data": str(args.data),
        "touch_trades": str(args.touch_trades),
        "through_trades": str(args.through_trades),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "tested_rows": len(rows),
        "summary_csv": str(summary_path),
        "report": str(report_path),
        "top_rows": rows[:12],
    }
    (args.out_dir / "exit_stress_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def stress_trades(
    base: pd.DataFrame,
    args: argparse.Namespace,
    scenario: str,
    affected_outcomes: set[str],
    adverse: float,
) -> list[Trade]:
    trades: list[Trade] = []
    equity = float(args.initial_capital)
    daily_net_by_date: dict[str, float] = defaultdict(float)
    commission_side = float(args.commission_per_share_side)
    commission_per_share = commission_side * 2
    for row in base.to_dict("records"):
        session_date = str(row["session_date"])
        daily_net = daily_net_by_date[session_date]
        if daily_net <= -float(args.daily_loss_limit):
            continue
        entry = float(row["entry"])
        stop_distance = max(0.0, entry - float(row["stop"]))
        remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net)
        max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
        max_capital_shares = math.floor(equity / max(entry + commission_side, 1e-9))
        shares = max(0, min(max_risk_shares, max_capital_shares))
        if shares <= 0:
            continue
        outcome = str(row["outcome"])
        original_exit = float(row["exit"])
        exit_price = original_exit - adverse if outcome in affected_outcomes else original_exit
        gross_per_share = exit_price - entry
        net_per_share = gross_per_share - commission_per_share
        net_pnl = net_per_share * shares
        trade = Trade(
            strategy_key=f"{row['strategy_key']}|exit_stress={scenario}",
            session_date=session_date,
            motif=str(row["motif"]),
            side=str(row["side"]),
            entry_index=int(row["entry_index"]),
            exit_index=int(row["exit_index"]),
            entry_time=str(row["entry_time"]),
            exit_time=str(row["exit_time"]),
            entry=round(entry, 6),
            exit=round(exit_price, 6),
            stop=round(float(row["stop"]), 6),
            target=round(float(row["target"]), 6),
            gross_per_share=round(gross_per_share, 6),
            commission_per_share=round(commission_per_share, 6),
            net_per_share=round(net_per_share, 6),
            shares=shares,
            notional=round(entry * shares, 2),
            equity_before=round(equity, 6),
            equity_after=round(equity + net_pnl, 6),
            net_pnl=round(net_pnl, 6),
            outcome=outcome,
            hold_minutes=int(row["hold_minutes"]),
        )
        trades.append(trade)
        equity = trade.equity_after
        daily_net_by_date[session_date] += trade.net_pnl
    return trades


def summarize(trades: list[Trade], split_date: str, recent_start: date) -> dict[str, Any]:
    return {
        "all": summarize_subset(trades),
        "validation": summarize_subset([trade for trade in trades if trade.session_date >= split_date]),
        "recent": summarize_subset([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]),
    }


def summarize_subset(trades: list[Trade]) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "total_net_pnl": 0.0,
            "worst_day": 0.0,
            "time_exit_pct": 0.0,
            "profit_factor": 0.0,
            "outcomes": {},
        }
    wins = [trade.net_pnl for trade in trades if trade.net_pnl > 0]
    losses = [trade.net_pnl for trade in trades if trade.net_pnl <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = -sum(losses) / len(losses) if losses else 0.0
    daily: dict[str, float] = defaultdict(float)
    outcomes = Counter(trade.outcome for trade in trades)
    for trade in trades:
        daily[trade.session_date] += trade.net_pnl
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "payoff_ratio": avg_win / avg_loss if avg_loss else (999999.0 if wins else 0.0),
        "total_net_pnl": sum(trade.net_pnl for trade in trades),
        "worst_day": min([0.0, *daily.values()]) if daily else 0.0,
        "time_exit_pct": outcomes.get("time_exit", 0) / len(trades),
        "profit_factor": sum(wins) / (-sum(losses)) if losses else (999999.0 if wins else 0.0),
        "outcomes": dict(outcomes),
    }


def flatten_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for scope, subset in metrics.items():
        for key, value in subset.items():
            if key == "outcomes":
                row[f"{scope}_outcomes"] = json.dumps(value, sort_keys=True)
            else:
                row[f"{scope}_{key}"] = value
    return row


def goal_checks(row: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "pass_all_win": float(row.get("all_win_rate", 0.0)) >= 0.60,
        "pass_all_payoff": float(row.get("all_payoff_ratio", 0.0)) > 1.0,
        "pass_all_pnl": float(row.get("all_total_net_pnl", 0.0)) > 0.0,
        "pass_all_worst_day": float(row.get("all_worst_day", 0.0)) >= -490.0,
        "pass_all_time_exit": float(row.get("all_time_exit_pct", 0.0)) < 0.20,
        "pass_validation_win": float(row.get("validation_win_rate", 0.0)) >= 0.60,
        "pass_validation_payoff": float(row.get("validation_payoff_ratio", 0.0)) > 1.0,
        "pass_validation_pnl": float(row.get("validation_total_net_pnl", 0.0)) > 0.0,
        "pass_validation_worst_day": float(row.get("validation_worst_day", 0.0)) >= -490.0,
        "pass_recent_win": float(row.get("recent_win_rate", 0.0)) >= 0.60,
        "pass_recent_payoff": float(row.get("recent_payoff_ratio", 0.0)) > 1.0,
        "pass_recent_pnl": float(row.get("recent_total_net_pnl", 0.0)) > 0.0,
        "pass_recent_worst_day": float(row.get("recent_worst_day", 0.0)) >= -490.0,
    }
    return {**checks, "goal_shape_pass": all(checks.values())}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["entry_case"],
        bool(row.get("goal_shape_pass", False)),
        -float(row.get("adverse_per_share", 0.0)),
        float(row.get("all_total_net_pnl", 0.0)),
    )


def export_key_scenarios(out_dir: Path, trades_by_key: dict[str, list[Trade]]) -> None:
    targets = [
        "close_touch_ttl3|all_exit_adv_0.03",
        "close_through_0p01_ttl3|all_exit_adv_0.03",
        "close_through_0p01_ttl3|profit_realization_exit_adv_0.03",
        "close_through_0p01_ttl3|stop_exit_adv_0.03",
    ]
    for key in targets:
        trades = trades_by_key.get(key)
        if not trades:
            continue
        write_rows(out_dir / f"{safe_file_stem(key)}_trades.csv", [asdict(trade) for trade in trades])


def write_report(
    path: Path,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    split_date: str,
    recent_start: date,
) -> None:
    lines = [
        "# TQQQ Limit Exit Cost Stress",
        "",
        f"- touch trades: `{args.touch_trades}`",
        f"- through trades: `{args.through_trades}`",
        f"- split date: {split_date}",
        f"- recent start: {recent_start.isoformat()}",
        "",
        "## Key Scenarios",
        "",
        "| entry case | scenario | all win | all payoff | all net PnL | validation net PnL | recent net PnL | worst day | time_exit | pass |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    key_rows = [
        row
        for row in rows
        if row["scenario"]
        in {
            "none_exit_adv_0.00",
            "all_exit_adv_0.01",
            "all_exit_adv_0.02",
            "all_exit_adv_0.03",
            "profit_realization_exit_adv_0.03",
            "stop_exit_adv_0.03",
        }
    ]
    key_rows.sort(key=lambda row: (row["entry_case"], row["scenario"]))
    for row in key_rows:
        lines.append(
            "| "
            f"{row['entry_case']} | "
            f"{row['scenario']} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"{float(row['all_payoff_ratio']):.2f} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"${float(row['all_worst_day']):,.2f} | "
            f"{float(row['all_time_exit_pct']):.1%} | "
            f"{'pass' if row['goal_shape_pass'] else 'fail'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `all_exit_adv_X`: every exit prints X dollars per share worse than the bar-based exit price.",
            "- `profit_realization_exit_adv_X`: only target, profit checkpoint, and time exits are haircut.",
            "- `stop_exit_adv_X`: only stop-like exits are haircut.",
            "- Entry fills are fixed to the already selected limit-entry path; missed trades remain missed.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def safe_file_stem(value: str) -> str:
    return value.replace("|", "_").replace(".", "p").replace("-", "m").replace("/", "_")


if __name__ == "__main__":
    raise SystemExit(main())
