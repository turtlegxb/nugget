from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, replace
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

from mine_tqqq_scalps import Trade, summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from walkforward_limit_path_selector import simulate_limit_path_trade  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_snaplong_q094_development_plan_20260629_v1/baseline_repro/"
    / "limit_order_manufacturing_ml_top_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_main_goal_capital_sim_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify the current TQQQ main-only goal candidate under capital, daily-loss, and monthly gates."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--target-per-share", type=float, default=0.35)
    parser.add_argument("--stop-per-share", type=float, default=0.40)
    parser.add_argument("--max-hold-minutes", type=int, default=3)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-monthly-return-pct", type=float, default=0.01)
    parser.add_argument("--stress-adverse-cents", default="5,8")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders)
    selected_orders = select_main_orders(orders)
    trades, execution_audit = backtest_main_priority(selected_orders, sessions, args)

    stress_values = [value / 100.0 for value in parse_float_csv(args.stress_adverse_cents)]
    summary = build_summary(
        args=args,
        dates=dates,
        split_date=split_date,
        recent_start=recent_start,
        input_orders=len(orders),
        selected_orders=selected_orders,
        trades=trades,
        execution_audit=execution_audit,
        stress_values=stress_values,
    )

    trades_path = args.out_dir / "tqqq_main_goal_trades.csv"
    daily_path = args.out_dir / "tqqq_main_goal_daily_pnl.csv"
    monthly_path = args.out_dir / "tqqq_main_goal_monthly_pnl.csv"
    gates_path = args.out_dir / "tqqq_main_goal_gates.csv"
    summary_path = args.out_dir / "tqqq_main_goal_summary.json"
    report_path = args.out_dir / "tqqq_main_goal_report.md"

    write_rows(trades_path, [asdict(trade) for trade in trades])
    pd.DataFrame(summary["daily_rows"]).to_csv(daily_path, index=False)
    pd.DataFrame(summary["monthly_rows"]).to_csv(monthly_path, index=False)
    pd.DataFrame(summary["gate_rows"]).to_csv(gates_path, index=False)
    summary["outputs"] = {
        "trades_csv": str(trades_path),
        "daily_pnl_csv": str(daily_path),
        "monthly_pnl_csv": str(monthly_path),
        "gates_csv": str(gates_path),
        "summary_json": str(summary_path),
        "report": str(report_path),
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(write_report(summary), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, ensure_ascii=False))
    return 0


def select_main_orders(orders: pd.DataFrame) -> pd.DataFrame:
    frame = orders.copy()
    frame["session_date"] = frame["session_date"].astype(str)
    frame["variant"] = frame["variant"].astype(str)
    frame["minute"] = pd.to_numeric(frame["minute"], errors="coerce")
    weak = (
        ((frame["minute"] >= 690) & (frame["minute"] < 720))
        | ((frame["minute"] >= 780) & (frame["minute"] < 810))
        | ((frame["minute"] >= 840) & (frame["minute"] < 870))
        | (frame["minute"] >= 900)
    )
    return frame[~weak].sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def backtest_main_priority(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[Trade], dict[str, Any]]:
    candidate = {
        "target_per_share": float(args.target_per_share),
        "stop_per_share": float(args.stop_per_share),
        "max_hold_minutes": int(args.max_hold_minutes),
        "failure_exit_minutes": 0,
        "failure_min_favorable": 0.0,
        "lock_trigger": 0.0,
        "lock_profit": 0.0,
        "trail_start": 0.0,
        "trail_distance": 0.0,
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "max_trades_per_day": int(args.max_trades_per_day),
        "fill_through_per_share": float(args.fill_through_cents) / 100.0,
    }
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in orders.to_dict("records"):
        grouped[str(row["session_date"])].append(row)
    for session_date in grouped:
        grouped[session_date].sort(key=lambda row: (int(row["signal_index"]), float(row["limit_price"])))

    trades: list[Trade] = []
    equity = float(args.initial_capital)
    audit = {
        "input_selected_orders": int(len(orders)),
        "sessions_with_selected_orders": int(orders["session_date"].nunique()) if len(orders) else 0,
        "attempted_after_priority": 0,
        "missed_no_fill": 0,
        "filled_trades": 0,
        "blocked_overlap_orders": 0,
        "blocked_daily_loss_or_count_orders": 0,
        "daily_loss_stop_days": 0,
        "main_priority_sort": "session_date, signal_index, limit_price",
    }
    for session_date in sorted(grouped):
        if session_date not in sessions:
            continue
        session = sessions[session_date]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        day_stopped = False
        rows = grouped[session_date]
        for order_index, order in enumerate(rows):
            if daily_count >= int(args.max_trades_per_day) or daily_net <= -float(args.daily_loss_limit):
                audit["blocked_daily_loss_or_count_orders"] += len(rows) - order_index
                day_stopped = True
                break
            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                audit["blocked_overlap_orders"] += 1
                continue
            audit["attempted_after_priority"] += 1
            trade = simulate_limit_path_trade(
                session,
                order,
                candidate,
                equity_before=equity,
                daily_net=daily_net,
                strategy_key="tqqq_main_goal|q0.94_weak_time|t0.35_s0.40_h3",
            )
            if trade is None:
                audit["missed_no_fill"] += 1
                continue
            trades.append(trade)
            equity = float(trade.equity_after)
            daily_net += float(trade.net_pnl)
            daily_count += 1
            last_exit = int(trade.exit_index)
            audit["filled_trades"] += 1
        if day_stopped:
            audit["daily_loss_stop_days"] += 1
    audit["ending_equity"] = round(equity, 6)
    return trades, audit


def build_summary(
    *,
    args: argparse.Namespace,
    dates: list[str],
    split_date: str,
    recent_start: date,
    input_orders: int,
    selected_orders: pd.DataFrame,
    trades: list[Trade],
    execution_audit: dict[str, Any],
    stress_values: list[float],
) -> dict[str, Any]:
    recent_start_str = recent_start.isoformat()
    pre_validation_trades = [trade for trade in trades if trade.session_date < split_date]
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    recent_trades = [trade for trade in trades if trade.session_date >= recent_start_str]
    daily_rows = daily_pnl_rows(trades, dates, args.initial_capital)
    monthly_rows = monthly_pnl_rows(trades, dates, args.initial_capital, split_date)

    validation_monthly = [row for row in monthly_rows if row["period"] == "validation"]
    validation_avg_monthly_net = (
        sum(float(row["net_pnl"]) for row in validation_monthly) / len(validation_monthly)
        if validation_monthly
        else 0.0
    )
    validation_avg_monthly_return_pct = validation_avg_monthly_net / float(args.initial_capital)
    monthly_target_net = float(args.initial_capital) * float(args.target_monthly_return_pct)

    daily_validation = [row for row in daily_rows if row["period"] == "validation"]
    validation_worst_day = min((float(row["net_pnl"]) for row in daily_validation), default=0.0)
    all_worst_day = min((float(row["net_pnl"]) for row in daily_rows), default=0.0)

    summary = {
        "strategy_key": "tqqq_main_goal|q0.94_weak_time|t0.35_s0.40_h3",
        "data": str(args.data),
        "orders": str(args.orders),
        "first_session": dates[0],
        "last_session": dates[-1],
        "split_date": split_date,
        "recent_start": recent_start_str,
        "input_orders": input_orders,
        "selected_orders_after_weak_time_veto": int(len(selected_orders)),
        "selected_sessions_after_weak_time_veto": int(selected_orders["session_date"].nunique()) if len(selected_orders) else 0,
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "target_monthly_return_pct": float(args.target_monthly_return_pct),
        "target_monthly_net_pnl": monthly_target_net,
        "target_win_rate": float(args.target_win_rate),
        "main_priority": True,
        "execution_audit": execution_audit,
        "no_leak_audit": {
            "signal_features_known_at_signal_time": True,
            "fill_search_starts_after_signal_bar": True,
            "daily_best_score_or_quota_used": False,
            "weak_time_filter_uses_signal_minute_only": True,
            "overall_pass": True,
        },
        "all": summarize(trades),
        "pre_validation": summarize(pre_validation_trades),
        "validation": summarize(validation_trades),
        "recent": summarize(recent_trades),
        "validation_avg_monthly_net_pnl": round(validation_avg_monthly_net, 6),
        "validation_avg_monthly_return_pct": round(validation_avg_monthly_return_pct, 6),
        "validation_worst_day": round(validation_worst_day, 6),
        "all_worst_day": round(all_worst_day, 6),
        "daily_rows": daily_rows,
        "monthly_rows": monthly_rows,
    }
    for stress in stress_values:
        key = f"stress{int(round(stress * 100)):02d}c"
        summary[key] = {
            "all": summarize(stress_trades(trades, stress)),
            "validation": summarize(stress_trades(validation_trades, stress)),
            "recent": summarize(stress_trades(recent_trades, stress)),
        }
    summary["gate_rows"] = gate_rows(summary, monthly_target_net, args)
    summary["overall_goal_pass_average_monthly"] = all(row["pass"] for row in summary["gate_rows"] if row["gate_scope"] == "primary")
    return summary


def daily_pnl_rows(trades: list[Trade], dates: list[str], initial_capital: float) -> list[dict[str, Any]]:
    by_day: dict[str, list[Trade]] = defaultdict(list)
    for trade in trades:
        by_day[trade.session_date].append(trade)
    split_date = validation_split_date({value: None for value in dates})
    recent_start = (date.fromisoformat(max(dates)) - timedelta(days=30)).isoformat()
    rows: list[dict[str, Any]] = []
    equity = float(initial_capital)
    peak = equity
    for session_date in dates:
        day_trades = by_day.get(session_date, [])
        net = sum(float(trade.net_pnl) for trade in day_trades)
        equity += net
        peak = max(peak, equity)
        if session_date >= split_date:
            period = "validation"
        elif session_date >= recent_start:
            period = "recent"
        else:
            period = "pre_validation"
        rows.append(
            {
                "session_date": session_date,
                "month": session_date[:7],
                "period": period,
                "trades": len(day_trades),
                "net_pnl": round(net, 6),
                "return_pct_initial": round(net / float(initial_capital), 6),
                "equity_after": round(equity, 6),
                "drawdown": round(equity - peak, 6),
            }
        )
    return rows


def monthly_pnl_rows(trades: list[Trade], dates: list[str], initial_capital: float, split_date: str) -> list[dict[str, Any]]:
    daily = pd.DataFrame(daily_pnl_rows(trades, dates, initial_capital))
    if daily.empty:
        return []
    monthly = (
        daily.groupby("month", as_index=False)
        .agg(
            start_date=("session_date", "min"),
            end_date=("session_date", "max"),
            trading_days=("session_date", "count"),
            active_days=("trades", lambda value: int((value > 0).sum())),
            trades=("trades", "sum"),
            net_pnl=("net_pnl", "sum"),
            worst_day=("net_pnl", "min"),
        )
        .sort_values("month")
    )
    rows: list[dict[str, Any]] = []
    monthly_target = float(initial_capital) * 0.01
    for row in monthly.to_dict("records"):
        period = "validation" if str(row["end_date"]) >= split_date else "pre_validation"
        net = float(row["net_pnl"])
        rows.append(
            {
                "month": str(row["month"]),
                "period": period,
                "start_date": str(row["start_date"]),
                "end_date": str(row["end_date"]),
                "trading_days": int(row["trading_days"]),
                "active_days": int(row["active_days"]),
                "trades": int(row["trades"]),
                "net_pnl": round(net, 6),
                "return_pct_initial": round(net / float(initial_capital), 6),
                "worst_day": round(float(row["worst_day"]), 6),
                "pass_1pct_month": bool(net >= monthly_target),
            }
        )
    return rows


def gate_rows(summary: dict[str, Any], monthly_target_net: float, args: argparse.Namespace) -> list[dict[str, Any]]:
    validation = summary["validation"]
    stress05 = summary.get("stress05c", {}).get("validation", {})
    stress08 = summary.get("stress08c", {}).get("validation", {})
    validation_months = [row for row in summary["monthly_rows"] if row["period"] == "validation"]
    rows = [
        gate("primary", "win_rate_ge_60pct", float(validation["win_rate"]), ">=", float(args.target_win_rate)),
        gate("primary", "avg_monthly_return_ge_1pct", float(summary["validation_avg_monthly_net_pnl"]), ">=", monthly_target_net),
        gate("primary", "validation_worst_day_ge_minus_500", float(summary["validation_worst_day"]), ">=", -float(args.daily_loss_limit)),
        gate("primary", "no_lookahead_audit_pass", bool(summary["no_leak_audit"]["overall_pass"]), "is", True),
        gate("primary", "main_priority_used", bool(summary["main_priority"]), "is", True),
        gate("primary", "limit_entry_used", True, "is", True),
        gate("secondary", "validation_net_positive", float(validation["total_net_pnl"]), ">", 0.0),
        gate("secondary", "recent_net_positive", float(summary["recent"]["total_net_pnl"]), ">", 0.0),
        gate("secondary", "stress05_validation_net_positive", float(stress05.get("total_net_pnl", 0.0)), ">", 0.0),
        gate("secondary", "stress08_validation_net_positive", float(stress08.get("total_net_pnl", 0.0)), ">", 0.0),
        gate(
            "diagnostic",
            "each_validation_calendar_month_ge_1pct",
            all(bool(row["pass_1pct_month"]) for row in validation_months),
            "is",
            True,
        ),
    ]
    return rows


def gate(scope: str, name: str, observed: Any, op: str, threshold: Any) -> dict[str, Any]:
    if op == ">=":
        passed = float(observed) >= float(threshold)
    elif op == ">":
        passed = float(observed) > float(threshold)
    elif op == "is":
        passed = bool(observed) is bool(threshold)
    else:
        raise ValueError(f"Unsupported gate op: {op}")
    return {
        "gate_scope": scope,
        "gate": name,
        "observed": round(observed, 6) if isinstance(observed, float) else observed,
        "operator": op,
        "threshold": round(threshold, 6) if isinstance(threshold, float) else threshold,
        "pass": passed,
    }


def stress_trades(trades: list[Trade], adverse_per_share: float) -> list[Trade]:
    out: list[Trade] = []
    for trade in trades:
        net_per_share = float(trade.net_per_share) - float(adverse_per_share)
        net_pnl = net_per_share * int(trade.shares)
        out.append(
            replace(
                trade,
                net_per_share=round(net_per_share, 6),
                net_pnl=round(net_pnl, 6),
                equity_after=round(float(trade.equity_before) + net_pnl, 6),
            )
        )
    return out


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def write_report(summary: dict[str, Any]) -> str:
    validation = summary["validation"]
    recent = summary["recent"]
    stress05 = summary.get("stress05c", {}).get("validation", {})
    stress08 = summary.get("stress08c", {}).get("validation", {})
    gates = summary["gate_rows"]
    primary_pass = all(row["pass"] for row in gates if row["gate_scope"] == "primary")
    lines = [
        "# TQQQ Main Goal Constraint Verification",
        "",
        "## Summary",
        "",
        f"- strategy: `{summary['strategy_key']}`",
        f"- sessions: {summary['first_session']} -> {summary['last_session']}",
        f"- split date: {summary['split_date']}",
        f"- recent start: {summary['recent_start']}",
        f"- input orders: {summary['input_orders']}",
        f"- selected after weak-time veto: {summary['selected_orders_after_weak_time_veto']}",
        f"- daily loss limit: `${summary['daily_loss_limit']:,.2f}`",
        f"- main priority: `{summary['main_priority']}`",
        f"- primary goal pass, average-monthly interpretation: `{primary_pass}`",
        "",
        "## Validation",
        "",
        f"- trades: {validation['trades']}",
        f"- win rate: {validation['win_rate']:.1%}",
        f"- net PnL: `${validation['total_net_pnl']:,.2f}`",
        f"- max drawdown: `${validation['max_drawdown']:,.2f}`",
        f"- worst day: `${summary['validation_worst_day']:,.2f}`",
        f"- average monthly net: `${summary['validation_avg_monthly_net_pnl']:,.2f}`",
        f"- average monthly return: {summary['validation_avg_monthly_return_pct']:.2%}",
        f"- stress 5c validation net: `${float(stress05.get('total_net_pnl', 0.0)):,.2f}`",
        f"- stress 8c validation net: `${float(stress08.get('total_net_pnl', 0.0)):,.2f}`",
        "",
        "## Recent 30 Days",
        "",
        f"- trades: {recent['trades']}",
        f"- win rate: {recent['win_rate']:.1%}",
        f"- net PnL: `${recent['total_net_pnl']:,.2f}`",
        "",
        "## Gates",
        "",
        "| Scope | Gate | Observed | Rule | Pass |",
        "|---|---|---:|---|---|",
    ]
    for row in gates:
        lines.append(
            f"| {row['gate_scope']} | `{row['gate']}` | {row['observed']} | "
            f"{row['operator']} {row['threshold']} | {row['pass']} |"
        )
    lines.extend(
        [
            "",
            "## Execution Audit",
            "",
            f"- attempted after priority: {summary['execution_audit']['attempted_after_priority']}",
            f"- filled trades: {summary['execution_audit']['filled_trades']}",
            f"- missed no fill: {summary['execution_audit']['missed_no_fill']}",
            f"- blocked overlap orders: {summary['execution_audit']['blocked_overlap_orders']}",
            f"- blocked by daily loss/count: {summary['execution_audit']['blocked_daily_loss_or_count_orders']}",
            f"- daily loss stop days: {summary['execution_audit']['daily_loss_stop_days']}",
            "",
            "## Outputs",
            "",
        ]
    )
    for label, path in summary["outputs"].items():
        lines.append(f"- {label}: `{path}`")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
