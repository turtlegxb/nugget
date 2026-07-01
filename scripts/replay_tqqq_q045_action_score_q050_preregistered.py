from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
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

from mine_tqqq_scalps import Trade, round_cent, summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from verify_tqqq_action_policy_goal_constraints import parse_float_csv, stress_trades  # noqa: E402
from verify_tqqq_main_goal_constraints import daily_pnl_rows, monthly_pnl_rows  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_action_score_nested_gate_20260629_v1"
    / "fixed_action_score_high_q0.50_orders.csv"
)
DEFAULT_ORIGINAL_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_action_score_fixed_q050_goal_probe_20260629_v1"
    / "tqqq_action_policy_goal_trades.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_action_score_fixed_q050_preregistered_replay_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-registered replay package for fixed TQQQ q0.45 action-score q0.50."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--original-trades", type=Path, default=DEFAULT_ORIGINAL_TRADES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fallback-fill-through-cents", type=float, default=3.0)
    parser.add_argument("--strategy-label", default="q0.450_action_score_fixed_q050")
    parser.add_argument(
        "--strategy-description",
        default="q0.45 action-policy + action_score train-window q0.50 drop gate + t0.65/s0.25/h45",
    )
    parser.add_argument("--gate-name", default="action_score_train_window_q0.50")
    parser.add_argument("--output-prefix", default="q050")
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
    orders = load_orders(args.orders)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base = replay_orders(orders, sessions, dates, args, replay_mode="base")
    conservative = replay_orders(orders, sessions, dates, args, replay_mode="conservative_same_bar")
    stress_values = [value / 100.0 for value in parse_float_csv(args.stress_adverse_cents)]
    base_summary = build_replay_summary(base, dates, split_date, recent_start, args, stress_values)
    conservative_summary = build_replay_summary(conservative, dates, split_date, recent_start, args, stress_values)
    original_diff = compare_to_original(base.trades, args.original_trades)

    outputs = write_outputs(args.out_dir, args.output_prefix, base, conservative, base_summary, conservative_summary, original_diff)
    package = {
        "generated_at": datetime.now(UTC).isoformat(),
        "strategy": str(args.strategy_description),
        "data": str(args.data),
        "orders": str(args.orders),
        "original_trades": str(args.original_trades),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "same_bar_policy": {
            "base": "Existing 1m replay; target/stop can trigger on the fill bar.",
            "conservative_same_bar": (
                "On fill bar, same-bar target credit is disabled. If the stop is touched on the fill bar, "
                "stop is taken; otherwise exit search resumes from the next bar."
            ),
        },
        "audit": {
            "no_retraining": True,
            "no_reselection": True,
            "no_new_threshold_search": True,
            "orders_are_fixed_selected_file": True,
            "uses_main_priority": True,
            "uses_daily_loss_stop": True,
            "decision_ledger_created": True,
            "daily_ledger_created": True,
        },
        "base": base_summary,
        "conservative_same_bar": conservative_summary,
        "base_vs_original": original_diff,
        "outputs": {key: str(value) for key, value in outputs.items()},
    }
    summary_path = args.out_dir / f"{args.output_prefix}_preregistered_replay_summary.json"
    report_path = args.out_dir / f"{args.output_prefix}_preregistered_replay_report.md"
    package["outputs"]["summary_json"] = str(summary_path)
    package["outputs"]["report"] = str(report_path)
    summary_path.write_text(json.dumps(to_native(package), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(write_report(package), encoding="utf-8")
    print(json.dumps(to_native(package), indent=2, sort_keys=True))
    return 0


class ReplayResult:
    def __init__(
        self,
        *,
        replay_mode: str,
        trades: list[Trade],
        order_ledger: list[dict[str, Any]],
        daily_ledger: list[dict[str, Any]],
        execution_audit: dict[str, Any],
    ) -> None:
        self.replay_mode = replay_mode
        self.trades = trades
        self.order_ledger = order_ledger
        self.daily_ledger = daily_ledger
        self.execution_audit = execution_audit


def load_orders(path: Path) -> pd.DataFrame:
    orders = pd.read_csv(path)
    orders["session_date"] = orders["session_date"].astype(str)
    orders["signal_index"] = pd.to_numeric(orders["signal_index"], errors="raise").astype(int)
    orders["limit_price"] = pd.to_numeric(orders["limit_price"], errors="raise")
    return orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def replay_orders(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    dates: list[str],
    args: argparse.Namespace,
    *,
    replay_mode: str,
) -> ReplayResult:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for order_id, row in enumerate(orders.to_dict("records"), start=1):
        row["order_id"] = order_id
        grouped[str(row["session_date"])].append(row)
    for session_date in grouped:
        grouped[session_date].sort(key=lambda row: (int(row["signal_index"]), float(row["limit_price"])))

    trades: list[Trade] = []
    order_ledger: list[dict[str, Any]] = []
    daily_ledger: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    audit = {
        "replay_mode": replay_mode,
        "input_selected_orders": int(len(orders)),
        "selected_sessions": int(orders["session_date"].nunique()) if len(orders) else 0,
        "max_orders_per_session": int(orders.groupby("session_date").size().max()) if len(orders) else 0,
        "attempted_after_priority": 0,
        "missed_no_fill": 0,
        "filled_trades": 0,
        "blocked_overlap_orders": 0,
        "blocked_daily_loss_or_count_orders": 0,
        "daily_loss_stop_days": 0,
        "same_bar_target_deferred": 0,
        "same_bar_stop_taken": 0,
        "same_bar_target_to_later_exit": 0,
        "main_priority_sort": "session_date, signal_index, limit_price",
    }
    for session_date in dates:
        rows = grouped.get(session_date, [])
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        day_blocked = 0
        day_submitted = 0
        day_filled = 0
        day_missed = 0
        day_same_bar_deferred = 0
        if session_date not in sessions:
            daily_ledger.append(daily_row(replay_mode, session_date, rows, 0, 0, 0, 0, 0.0, equity, False))
            continue
        session = sessions[session_date]
        for order_position, order in enumerate(rows):
            base = base_order_row(replay_mode, order, args)
            if daily_count >= int(args.max_trades_per_day) or daily_net <= -float(args.daily_loss_limit):
                blocked_count = len(rows) - order_position
                audit["blocked_daily_loss_or_count_orders"] += blocked_count
                day_blocked += blocked_count
                for blocked in rows[order_position:]:
                    order_ledger.append(
                        {
                            **base_order_row(replay_mode, blocked, args),
                            "decision_status": "blocked_daily_loss_or_count",
                            "daily_net_before": round(daily_net, 6),
                            "equity_before": round(equity, 6),
                        }
                    )
                break
            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                audit["blocked_overlap_orders"] += 1
                day_blocked += 1
                order_ledger.append(
                    {
                        **base,
                        "decision_status": "blocked_overlap",
                        "daily_net_before": round(daily_net, 6),
                        "equity_before": round(equity, 6),
                        "last_exit_index": last_exit,
                    }
                )
                continue
            audit["attempted_after_priority"] += 1
            day_submitted += 1
            candidate = candidate_from_order(order, args)
            conservative = replay_mode == "conservative_same_bar"
            trade, meta = simulate_trade(session, order, candidate, equity, daily_net, strategy_key(order, args), conservative)
            if trade is None:
                audit["missed_no_fill"] += 1
                day_missed += 1
                order_ledger.append(
                    {
                        **base,
                        "decision_status": "submitted_no_fill",
                        "daily_net_before": round(daily_net, 6),
                        "equity_before": round(equity, 6),
                        **meta,
                    }
                )
                continue
            trades.append(trade)
            equity = float(trade.equity_after)
            daily_net += float(trade.net_pnl)
            daily_count += 1
            last_exit = int(trade.exit_index)
            day_filled += 1
            audit["filled_trades"] += 1
            if meta.get("same_bar_target_deferred"):
                audit["same_bar_target_deferred"] += 1
                day_same_bar_deferred += 1
                if trade.outcome != "target" or trade.hold_minutes > 0:
                    audit["same_bar_target_to_later_exit"] += 1
            if meta.get("same_bar_stop_taken"):
                audit["same_bar_stop_taken"] += 1
            order_ledger.append(
                {
                    **base,
                    "decision_status": "filled",
                    "daily_net_before": round(daily_net - float(trade.net_pnl), 6),
                    "equity_before": trade.equity_before,
                    "entry_index": trade.entry_index,
                    "exit_index": trade.exit_index,
                    "entry_time": trade.entry_time,
                    "exit_time": trade.exit_time,
                    "entry": trade.entry,
                    "exit": trade.exit,
                    "stop": trade.stop,
                    "target": trade.target,
                    "shares": trade.shares,
                    "outcome": trade.outcome,
                    "hold_minutes": trade.hold_minutes,
                    "gross_per_share": trade.gross_per_share,
                    "net_per_share": trade.net_per_share,
                    "net_pnl": trade.net_pnl,
                    "equity_after": trade.equity_after,
                    **meta,
                }
            )
        stopped = bool(daily_net <= -float(args.daily_loss_limit))
        if stopped:
            audit["daily_loss_stop_days"] += 1
        daily_ledger.append(
            daily_row(
                replay_mode,
                session_date,
                rows,
                day_submitted,
                day_filled,
                day_missed,
                day_blocked,
                daily_net,
                equity,
                stopped,
                same_bar_deferred=day_same_bar_deferred,
            )
        )
    audit["ending_equity"] = round(equity, 6)
    return ReplayResult(
        replay_mode=replay_mode,
        trades=trades,
        order_ledger=order_ledger,
        daily_ledger=daily_ledger,
        execution_audit=audit,
    )


def simulate_trade(
    session: Any,
    order: dict[str, Any],
    candidate: dict[str, Any],
    equity_before: float,
    daily_net: float,
    strategy_key_value: str,
    conservative_same_bar: bool,
) -> tuple[Trade | None, dict[str, Any]]:
    side = str(order["side"])
    limit_price = float(order["limit_price"])
    signal_index = int(order["signal_index"])
    timeout = int(order["entry_timeout_bars"])
    fill_through = float(candidate.get("fill_through_per_share", 0.0))
    meta: dict[str, Any] = {
        "fill_through_per_share": round(fill_through, 6),
        "same_bar_target_deferred": False,
        "same_bar_stop_taken": False,
        "same_bar_both_hit": False,
    }
    fill_index: int | None = None
    for index in range(signal_index + 1, min(len(session), signal_index + timeout + 1)):
        if side == "long" and float(session.low[index]) <= limit_price - fill_through:
            fill_index = index
            break
        if side == "short" and float(session.high[index]) >= limit_price + fill_through:
            fill_index = index
            break
    if fill_index is None:
        return None, meta

    commission_side = float(candidate["commission_per_share_side"])
    commission_per_share = 2 * commission_side
    stop_distance = float(candidate["stop_per_share"])
    remaining_daily_loss = max(0.0, float(candidate["daily_loss_limit"]) + daily_net)
    max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(limit_price + commission_side, 1e-9))
    position_scale = float(order.get("wf_position_scale", order.get("position_scale", 1.0)))
    if not math.isfinite(position_scale):
        position_scale = 1.0
    shares = math.floor(max(0, min(max_risk_shares, max_capital_shares)) * max(0.0, position_scale))
    if shares <= 0:
        meta["zero_shares"] = True
        return None, meta

    target_distance = float(candidate["target_per_share"])
    max_exit_index = min(len(session) - 1, fill_index + int(candidate["max_hold_minutes"]))
    failure_minutes = int(candidate["failure_exit_minutes"])
    failure_min_favorable = float(candidate["failure_min_favorable"])
    lock_trigger = float(candidate["lock_trigger"])
    lock_profit = float(candidate["lock_profit"])
    trail_start = float(candidate["trail_start"])
    trail_distance = float(candidate["trail_distance"])

    if side == "long":
        initial_stop = round_cent(limit_price - stop_distance)
        target = round_cent(limit_price + target_distance)
    else:
        initial_stop = round_cent(limit_price + stop_distance)
        target = round_cent(limit_price - target_distance)

    active_stop = initial_stop
    best_favorable = 0.0
    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"

    for index in range(fill_index, max_exit_index + 1):
        open_price = float(session.open[index])
        if index > fill_index:
            if side == "long" and open_price <= active_stop:
                exit_index = index
                exit_price = open_price
                outcome = "stop_gap_open"
                break
            if side == "short" and open_price >= active_stop:
                exit_index = index
                exit_price = open_price
                outcome = "stop_gap_open"
                break

        if side == "long":
            stop_hit = float(session.low[index]) <= active_stop
            target_hit = float(session.high[index]) >= target
        else:
            stop_hit = float(session.high[index]) >= active_stop
            target_hit = float(session.low[index]) <= target

        if conservative_same_bar and index == fill_index:
            if target_hit:
                meta["same_bar_target_deferred"] = True
            if stop_hit and target_hit:
                meta["same_bar_both_hit"] = True
            if stop_hit:
                meta["same_bar_stop_taken"] = True
                exit_index = index
                exit_price = active_stop
                outcome = "stop"
                break
            # Ignore same-bar target and same-bar favorable movement because the 1m bar cannot prove ordering.
            continue

        if stop_hit and target_hit:
            exit_index = index
            exit_price = active_stop
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = active_stop
            outcome = "stop"
            break
        if target_hit:
            exit_index = index
            exit_price = target
            outcome = "target"
            break

        if side == "long":
            favorable = max(0.0, float(session.high[index]) - limit_price)
        else:
            favorable = max(0.0, limit_price - float(session.low[index]))
        best_favorable = max(best_favorable, favorable)

        if failure_minutes and index >= fill_index + failure_minutes and best_favorable < failure_min_favorable:
            exit_index = index
            exit_price = float(session.close[index])
            outcome = "failure_time_exit"
            break

        next_stop = active_stop
        if lock_trigger and best_favorable >= lock_trigger:
            if side == "long":
                next_stop = max(next_stop, round_cent(limit_price + lock_profit))
            else:
                next_stop = min(next_stop, round_cent(limit_price - lock_profit))
        if trail_start and best_favorable >= trail_start:
            if side == "long":
                next_stop = max(next_stop, round_cent(limit_price + best_favorable - trail_distance))
            else:
                next_stop = min(next_stop, round_cent(limit_price - best_favorable + trail_distance))
        active_stop = next_stop

    gross_per_share = exit_price - limit_price if side == "long" else limit_price - exit_price
    net_per_share = gross_per_share - commission_per_share
    net_pnl = net_per_share * shares
    equity_after = equity_before + net_pnl
    return (
        Trade(
            strategy_key=strategy_key_value,
            session_date=str(order["session_date"]),
            motif=str(order["motif"]),
            side=side,
            entry_index=fill_index,
            exit_index=exit_index,
            entry_time=session.timestamp[fill_index],
            exit_time=session.timestamp[exit_index],
            entry=round(limit_price, 6),
            exit=round(exit_price, 6),
            stop=round(active_stop, 6),
            target=round(target, 6),
            gross_per_share=round(gross_per_share, 6),
            commission_per_share=round(commission_per_share, 6),
            net_per_share=round(net_per_share, 6),
            shares=shares,
            notional=round(limit_price * shares, 2),
            equity_before=round(equity_before, 6),
            equity_after=round(equity_after, 6),
            net_pnl=round(net_pnl, 6),
            outcome=outcome,
            hold_minutes=max(0, exit_index - fill_index),
        ),
        meta,
    )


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
    value = order.get("ml_fill_through_cents", args.fallback_fill_through_cents)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = float(args.fallback_fill_through_cents)
    if not math.isfinite(parsed):
        parsed = float(args.fallback_fill_through_cents)
    return parsed / 100.0


def strategy_key(order: dict[str, Any], args: argparse.Namespace) -> str:
    return (
        f"tqqq_action_policy_goal|{args.strategy_label}|"
        f"t{float(order['wf_target_per_share']):.2f}_s{float(order['wf_stop_per_share']):.2f}_"
        f"h{int(order['wf_max_hold_minutes'])}"
    )


def base_order_row(replay_mode: str, order: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "replay_mode": replay_mode,
        "order_id": int(order["order_id"]),
        "session_date": str(order["session_date"]),
        "signal_time": str(order.get("signal_time", "")),
        "signal_index": int(order["signal_index"]),
        "limit_price": round(float(order["limit_price"]), 6),
        "action_score": round(float(order.get("action_score", 0.0)), 6),
        "action_threshold": round(float(order.get("action_threshold", 0.0)), 6),
        "gate_name": str(args.gate_name),
        "gate_pass": True,
        "target_per_share": round(float(order["wf_target_per_share"]), 6),
        "stop_per_share": round(float(order["wf_stop_per_share"]), 6),
        "max_hold_minutes": int(order["wf_max_hold_minutes"]),
        "fill_through_cents": round(float(order.get("ml_fill_through_cents", 3.0)), 6),
    }


def daily_row(
    replay_mode: str,
    session_date: str,
    rows: list[dict[str, Any]],
    submitted: int,
    filled: int,
    missed: int,
    blocked: int,
    daily_net: float,
    ending_equity: float,
    stopped: bool,
    *,
    same_bar_deferred: int = 0,
) -> dict[str, Any]:
    return {
        "replay_mode": replay_mode,
        "session_date": session_date,
        "selected_orders": int(len(rows)),
        "submitted_orders": int(submitted),
        "filled_trades": int(filled),
        "missed_no_fill": int(missed),
        "blocked_orders": int(blocked),
        "same_bar_target_deferred": int(same_bar_deferred),
        "daily_net_pnl": round(float(daily_net), 6),
        "ending_equity": round(float(ending_equity), 6),
        "daily_loss_stop_triggered": bool(stopped),
    }


def build_replay_summary(
    result: ReplayResult,
    dates: list[str],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
    stress_values: list[float],
) -> dict[str, Any]:
    recent_start_str = recent_start.isoformat()
    trades = result.trades
    pre_validation = [trade for trade in trades if trade.session_date < split_date]
    validation = [trade for trade in trades if trade.session_date >= split_date]
    recent = [trade for trade in trades if trade.session_date >= recent_start_str]
    daily_rows = daily_pnl_rows(trades, dates, args.initial_capital)
    monthly_rows = monthly_pnl_rows(trades, dates, args.initial_capital, split_date)
    validation_monthly = [row for row in monthly_rows if row["period"] == "validation"]
    avg_monthly = (
        sum(float(row["net_pnl"]) for row in validation_monthly) / len(validation_monthly)
        if validation_monthly
        else 0.0
    )
    monthly_target = float(args.initial_capital) * float(args.target_monthly_return_pct)
    validation_daily = [row for row in daily_rows if row["period"] == "validation"]
    worst_day = min((float(row["net_pnl"]) for row in validation_daily), default=0.0)
    summary = {
        "replay_mode": result.replay_mode,
        "execution_audit": result.execution_audit,
        "all": summarize(trades),
        "pre_validation": summarize(pre_validation),
        "validation": summarize(validation),
        "recent": summarize(recent),
        "validation_avg_monthly_net_pnl": round(avg_monthly, 6),
        "validation_avg_monthly_return_pct": round(avg_monthly / float(args.initial_capital), 6),
        "validation_worst_day": round(worst_day, 6),
        "validation_months_ge_target": int(sum(float(row["net_pnl"]) >= monthly_target for row in validation_monthly)),
        "validation_month_count": int(len(validation_monthly)),
        "strict_monthly_pass": bool(all(float(row["net_pnl"]) >= monthly_target for row in validation_monthly)),
        "failed_months": [
            {"month": row["month"], "net_pnl": float(row["net_pnl"])}
            for row in validation_monthly
            if float(row["net_pnl"]) < monthly_target
        ],
    }
    for stress in stress_values:
        key = f"stress{int(round(stress * 100)):02d}c"
        summary[key] = {
            "validation": summarize(stress_trades(validation, stress)),
            "recent": summarize(stress_trades(recent, stress)),
        }
    summary["gates"] = {
        "win_rate_ge_60pct": bool(summary["validation"]["win_rate"] >= float(args.target_win_rate)),
        "avg_monthly_ge_1pct": bool(summary["validation_avg_monthly_net_pnl"] >= monthly_target),
        "worst_day_ge_minus_500": bool(summary["validation_worst_day"] >= -float(args.daily_loss_limit)),
        "validation_net_positive": bool(summary["validation"]["total_net_pnl"] > 0.0),
        "recent_net_positive": bool(summary["recent"]["total_net_pnl"] > 0.0),
        "stress05_validation_net_positive": bool(summary.get("stress05c", {}).get("validation", {}).get("total_net_pnl", 0.0) > 0.0),
        "stress08_validation_net_positive": bool(summary.get("stress08c", {}).get("validation", {}).get("total_net_pnl", 0.0) > 0.0),
        "strict_monthly_pass": bool(summary["strict_monthly_pass"]),
    }
    return summary


def compare_to_original(base_trades: list[Trade], original_path: Path) -> dict[str, Any]:
    if not original_path.exists():
        return {"original_exists": False}
    original = pd.read_csv(original_path)
    base = pd.DataFrame([asdict(trade) for trade in base_trades])
    compare_cols = ["session_date", "entry_time", "exit_time", "entry", "exit", "net_pnl", "outcome", "hold_minutes"]
    if len(original) != len(base):
        count_match = False
    else:
        count_match = True
    diffs = []
    for idx in range(min(len(original), len(base))):
        row_diff: dict[str, Any] = {"row": idx + 1}
        changed = False
        for col in compare_cols:
            left = original.iloc[idx].get(col, None)
            right = base.iloc[idx].get(col, None)
            if isinstance(left, float) or isinstance(right, float):
                same = abs(float(left) - float(right)) < 1e-6
            else:
                same = str(left) == str(right)
            if not same:
                row_diff[f"original_{col}"] = left
                row_diff[f"base_{col}"] = right
                changed = True
        if changed:
            diffs.append(row_diff)
    return {
        "original_exists": True,
        "original_rows": int(len(original)),
        "base_rows": int(len(base)),
        "row_count_match": bool(count_match),
        "diff_rows": int(len(diffs)),
        "first_diffs": diffs[:10],
    }


def write_outputs(
    out_dir: Path,
    output_prefix: str,
    base: ReplayResult,
    conservative: ReplayResult,
    base_summary: dict[str, Any],
    conservative_summary: dict[str, Any],
    original_diff: dict[str, Any],
) -> dict[str, Path]:
    outputs = {
        "base_trades_csv": out_dir / f"{output_prefix}_base_trades.csv",
        "conservative_trades_csv": out_dir / f"{output_prefix}_conservative_same_bar_trades.csv",
        "order_decision_ledger_csv": out_dir / f"{output_prefix}_order_decision_ledger.csv",
        "daily_decision_ledger_csv": out_dir / f"{output_prefix}_daily_decision_ledger.csv",
        "replay_compare_csv": out_dir / f"{output_prefix}_base_vs_conservative_compare.csv",
        "base_original_diff_json": out_dir / f"{output_prefix}_base_vs_original_diff.json",
    }
    write_rows(outputs["base_trades_csv"], [asdict(trade) for trade in base.trades])
    write_rows(outputs["conservative_trades_csv"], [asdict(trade) for trade in conservative.trades])
    pd.DataFrame(base.order_ledger + conservative.order_ledger).to_csv(outputs["order_decision_ledger_csv"], index=False)
    pd.DataFrame(base.daily_ledger + conservative.daily_ledger).to_csv(outputs["daily_decision_ledger_csv"], index=False)
    compare_rows = []
    for label, summary in [("base", base_summary), ("conservative_same_bar", conservative_summary)]:
        compare_rows.append(
            {
                "replay_mode": label,
                "validation_trades": summary["validation"]["trades"],
                "validation_win_rate": summary["validation"]["win_rate"],
                "validation_net_pnl": summary["validation"]["total_net_pnl"],
                "validation_avg_monthly_net_pnl": summary["validation_avg_monthly_net_pnl"],
                "validation_worst_day": summary["validation_worst_day"],
                "validation_max_drawdown": summary["validation"]["max_drawdown"],
                "stress08_validation_net_pnl": summary.get("stress08c", {}).get("validation", {}).get("total_net_pnl", 0.0),
                "recent_trades": summary["recent"]["trades"],
                "recent_win_rate": summary["recent"]["win_rate"],
                "recent_net_pnl": summary["recent"]["total_net_pnl"],
                "same_bar_target_deferred": summary["execution_audit"]["same_bar_target_deferred"],
                "strict_monthly_pass": summary["strict_monthly_pass"],
            }
        )
    pd.DataFrame(compare_rows).to_csv(outputs["replay_compare_csv"], index=False)
    outputs["base_original_diff_json"].write_text(json.dumps(to_native(original_diff), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return outputs


def write_report(package: dict[str, Any]) -> str:
    base = package["base"]
    cons = package["conservative_same_bar"]
    diff = package["base_vs_original"]
    lines = [
        f"# TQQQ {package['strategy']} Pre-Registered Replay",
        "",
        "## Scope",
        "",
        "- Uses the fixed selected-order file only.",
        "- No retraining, no reselection, no threshold scan.",
        "- Produces base replay and a conservative same-bar replay.",
        "- Produces order-level and day-level decision ledgers.",
        "",
        "## Base vs Original",
        "",
        f"- original rows: {diff.get('original_rows')}",
        f"- base rows: {diff.get('base_rows')}",
        f"- row count match: {diff.get('row_count_match')}",
        f"- diff rows: {diff.get('diff_rows')}",
        "",
        "## Replay Comparison",
        "",
        "| mode | validation trades | win | net | avg month | stress8 net | recent net | same-bar deferred | strict monthly |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, summary in [("base", base), ("conservative", cons)]:
        lines.append(
            f"| {label} | {summary['validation']['trades']} | {summary['validation']['win_rate']:.1%} | "
            f"${summary['validation']['total_net_pnl']:,.2f} | ${summary['validation_avg_monthly_net_pnl']:,.2f} | "
            f"${summary.get('stress08c', {}).get('validation', {}).get('total_net_pnl', 0.0):,.2f} | "
            f"${summary['recent']['total_net_pnl']:,.2f} | "
            f"{summary['execution_audit']['same_bar_target_deferred']} | {summary['strict_monthly_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Conservative Policy",
            "",
            package["same_bar_policy"]["conservative_same_bar"],
            "",
            "## Conservative Failed Months",
            "",
        ]
    )
    if cons["failed_months"]:
        for row in cons["failed_months"]:
            lines.append(f"- {row['month']}: ${row['net_pnl']:,.2f}")
    else:
        lines.append("- none")
    lines.extend(["", "## Outputs", ""])
    for label, path in package["outputs"].items():
        lines.append(f"- {label}: `{path}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
