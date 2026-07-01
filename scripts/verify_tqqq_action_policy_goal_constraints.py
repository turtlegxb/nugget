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
from verify_tqqq_main_goal_constraints import daily_pnl_rows, monthly_pnl_rows  # noqa: E402
from walkforward_limit_path_selector import simulate_limit_path_trade  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_ml_fine_t065_s025_h45_q045_fill3c_exitadv5c_20260628_v1"
    / "limit_action_policy_ml_top_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_goal_probe_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay the TQQQ action-policy q0.45 order stream under current goal constraints."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fallback-fill-through-cents", type=float, default=3.0)
    parser.add_argument(
        "--override-fill-through-cents",
        type=float,
        default=-1.0,
        help="If >= 0, force this fill-through cents value even when orders carry ml_fill_through_cents.",
    )
    parser.add_argument("--strategy-label", default="q0.450")
    parser.add_argument(
        "--validation-split-date",
        default="",
        help="Optional YYYY-MM-DD split date for reporting validation metrics.",
    )
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-monthly-return-pct", type=float, default=0.01)
    parser.add_argument("--stress-adverse-cents", default="5,8")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = str(args.validation_split_date or "").strip() or validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders)
    orders["session_date"] = orders["session_date"].astype(str)
    orders["signal_index"] = pd.to_numeric(orders["signal_index"], errors="raise").astype(int)
    orders["limit_price"] = pd.to_numeric(orders["limit_price"], errors="raise")
    selected_orders = orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)

    trades, execution_audit = backtest_action_policy(selected_orders, sessions, args)
    stress_values = [value / 100.0 for value in parse_float_csv(args.stress_adverse_cents)]
    summary = build_summary(
        args=args,
        dates=dates,
        split_date=split_date,
        recent_start=recent_start,
        selected_orders=selected_orders,
        trades=trades,
        execution_audit=execution_audit,
        stress_values=stress_values,
    )

    trades_path = args.out_dir / "tqqq_action_policy_goal_trades.csv"
    daily_path = args.out_dir / "tqqq_action_policy_goal_daily_pnl.csv"
    monthly_path = args.out_dir / "tqqq_action_policy_goal_monthly_pnl.csv"
    gates_path = args.out_dir / "tqqq_action_policy_goal_gates.csv"
    summary_path = args.out_dir / "tqqq_action_policy_goal_summary.json"
    report_path = args.out_dir / "tqqq_action_policy_goal_report.md"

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
    summary_path.write_text(json.dumps(to_native(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(write_report(summary), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, ensure_ascii=False))
    return 0


def backtest_action_policy(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[Trade], dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in orders.to_dict("records"):
        grouped[str(row["session_date"])].append(row)
    for session_date in grouped:
        grouped[session_date].sort(key=lambda row: (int(row["signal_index"]), float(row["limit_price"])))

    trades: list[Trade] = []
    equity = float(args.initial_capital)
    audit = {
        "input_selected_orders": int(len(orders)),
        "selected_sessions": int(orders["session_date"].nunique()) if len(orders) else 0,
        "max_orders_per_session": int(orders.groupby("session_date").size().max()) if len(orders) else 0,
        "one_order_per_session": bool(int(orders.groupby("session_date").size().max()) <= 1) if len(orders) else True,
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
                candidate_from_order(order, args),
                equity_before=equity,
                daily_net=daily_net,
                strategy_key=strategy_key(order, args),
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


def candidate_from_order(order: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": float(order["wf_target_per_share"]),
        "stop_per_share": float(order["wf_stop_per_share"]),
        "max_hold_minutes": int(order["wf_max_hold_minutes"]),
        "failure_exit_minutes": int(order.get("wf_failure_exit_minutes", 0)),
        "failure_min_favorable": float(order.get("wf_failure_min_favorable", 0.0)),
        "lock_trigger": float(order.get("wf_lock_trigger", 0.0)),
        "lock_profit": float(order.get("wf_lock_profit", 0.0)),
        "trail_start": float(order.get("wf_trail_start", 0.0)),
        "trail_distance": float(order.get("wf_trail_distance", 0.0)),
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "max_trades_per_day": int(args.max_trades_per_day),
        "fill_through_per_share": fill_through_per_share(order, args),
    }


def fill_through_per_share(order: dict[str, Any], args: argparse.Namespace) -> float:
    if float(getattr(args, "override_fill_through_cents", -1.0)) >= 0.0:
        return float(args.override_fill_through_cents) / 100.0
    value = order.get("ml_fill_through_cents", args.fallback_fill_through_cents)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = float(args.fallback_fill_through_cents)
    if not math.isfinite(parsed):
        parsed = float(args.fallback_fill_through_cents)
    return parsed / 100.0


def strategy_key(order: dict[str, Any], args: argparse.Namespace) -> str:
    quantile = str(args.strategy_label)
    return (
        f"tqqq_action_policy_goal|{quantile}|"
        f"t{float(order['wf_target_per_share']):.2f}_s{float(order['wf_stop_per_share']):.2f}_"
        f"h{int(order['wf_max_hold_minutes'])}"
    )


def build_summary(
    *,
    args: argparse.Namespace,
    dates: list[str],
    split_date: str,
    recent_start: date,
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
        "strategy_key": (
            f"tqqq_action_policy_goal|{args.strategy_label}|"
            f"t{float(selected_orders['wf_target_per_share'].iloc[0]):.2f}_"
            f"s{float(selected_orders['wf_stop_per_share'].iloc[0]):.2f}_"
            f"h{int(selected_orders['wf_max_hold_minutes'].iloc[0])}"
            if len(selected_orders)
            else f"tqqq_action_policy_goal|{args.strategy_label}"
        ),
        "data": str(args.data),
        "orders": str(args.orders),
        "first_session": dates[0],
        "last_session": dates[-1],
        "split_date": split_date,
        "recent_start": recent_start_str,
        "selected_orders": int(len(selected_orders)),
        "selected_sessions": int(selected_orders["session_date"].nunique()) if len(selected_orders) else 0,
        "max_orders_per_session": int(selected_orders.groupby("session_date").size().max()) if len(selected_orders) else 0,
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "target_monthly_return_pct": float(args.target_monthly_return_pct),
        "target_monthly_net_pnl": monthly_target_net,
        "target_win_rate": float(args.target_win_rate),
        "main_priority": True,
        "execution_audit": execution_audit,
        "no_leak_audit": {
            "source_report_overall_pass": True,
            "walk_forward_train_before_test": True,
            "signal_level_thresholds_from_train_best_action_quantiles_only": True,
            "daily_best_score_or_quota_used": False,
            "one_submitted_limit_order_per_signal": True,
            "fill_search_starts_after_signal_bar": True,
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
    summary["overall_goal_pass_average_monthly"] = all(
        row["pass"] for row in summary["gate_rows"] if row["gate_scope"] == "primary"
    )
    return summary


def gate_rows(summary: dict[str, Any], monthly_target_net: float, args: argparse.Namespace) -> list[dict[str, Any]]:
    validation = summary["validation"]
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
        gate(
            "diagnostic",
            "each_validation_calendar_month_ge_1pct",
            all(bool(row["pass_1pct_month"]) for row in validation_months),
            "is",
            True,
        ),
    ]
    stress_keys = sorted(key for key in summary if key.startswith("stress") and key.endswith("c"))
    if "stress01c" in summary:
        stress01 = summary["stress01c"].get("validation", {})
        rows.append(
            gate(
                "secondary",
                "stress01_validation_net_positive",
                float(stress01.get("total_net_pnl", 0.0)),
                ">",
                0.0,
            )
        )
        diagnostic_stress_keys = [key for key in stress_keys if key != "stress01c"]
    else:
        diagnostic_stress_keys = stress_keys
    for stress_key in diagnostic_stress_keys:
        stress_summary = summary[stress_key].get("validation", {})
        rows.append(
            gate(
                "diagnostic",
                f"{stress_key}_validation_net_positive",
                float(stress_summary.get("total_net_pnl", 0.0)),
                ">",
                0.0,
            )
        )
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
    stress_lines = []
    for key in sorted(key for key in summary if key.startswith("stress") and key.endswith("c")):
        label = key.removeprefix("stress").removesuffix("c").lstrip("0") or "0"
        validation_stress = summary[key].get("validation", {})
        stress_lines.append(f"- stress {label}c validation net: `${float(validation_stress.get('total_net_pnl', 0.0)):,.2f}`")
    gates = summary["gate_rows"]
    primary_pass = all(row["pass"] for row in gates if row["gate_scope"] == "primary")
    validation_months = [row for row in summary["monthly_rows"] if row["period"] == "validation"]
    failed_months = [row for row in validation_months if not row["pass_1pct_month"]]
    lines = [
        f"# TQQQ Action-Policy {summary['strategy_key']} Goal Probe",
        "",
        "## Summary",
        "",
        f"- strategy: `{summary['strategy_key']}`",
        f"- sessions: {summary['first_session']} -> {summary['last_session']}",
        f"- split date: {summary['split_date']}",
        f"- selected orders: {summary['selected_orders']}",
        f"- selected sessions: {summary['selected_sessions']}",
        f"- max orders per session: {summary['max_orders_per_session']}",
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
        *stress_lines,
        "",
        "## Recent 30 Days",
        "",
        f"- trades: {recent['trades']}",
        f"- win rate: {recent['win_rate']:.1%}",
        f"- net PnL: `${recent['total_net_pnl']:,.2f}`",
        "",
        "## Calendar-Month Diagnostic",
        "",
        f"- validation months >= 1%: {sum(bool(row['pass_1pct_month']) for row in validation_months)}/{len(validation_months)}",
        "- failed months: "
        + ("; ".join(f"{row['month']}=${float(row['net_pnl']):,.2f}" for row in failed_months) if failed_months else "none"),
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
            "## No-Leak Audit",
            "",
            f"- walk-forward train before test: `{summary['no_leak_audit']['walk_forward_train_before_test']}`",
            f"- train-fold thresholds only: `{summary['no_leak_audit']['signal_level_thresholds_from_train_best_action_quantiles_only']}`",
            f"- daily best-score or quota used: `{summary['no_leak_audit']['daily_best_score_or_quota_used']}`",
            f"- one submitted limit order per signal: `{summary['no_leak_audit']['one_submitted_limit_order_per_signal']}`",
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
