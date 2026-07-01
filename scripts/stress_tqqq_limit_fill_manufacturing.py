from __future__ import annotations

import argparse
import json
import math
import random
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
from walkforward_limit_path_selector import round_cent  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_ORDERS = (
    ROOT_DIR / "data/research/tqqq_extended_position_sizing_v1/pre60_risk_on_q0_40_low0_25_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_fill_manufacturing_stress_v1"


@dataclass(frozen=True)
class FillScenario:
    fill_through_cents: float
    entry_participation_pct: float
    min_fill_fraction: float
    exit_adverse_cents: float
    touch_fill_probability: float | None = None
    random_seed: int | None = None

    @property
    def fill_through_per_share(self) -> float:
        return self.fill_through_cents / 100.0

    @property
    def entry_participation_rate(self) -> float:
        return self.entry_participation_pct / 100.0

    @property
    def exit_adverse_per_share(self) -> float:
        return self.exit_adverse_cents / 100.0

    @property
    def key(self) -> str:
        parts = [
            f"fill{self.fill_through_cents:g}c",
            f"part{self.entry_participation_pct:g}pct",
            f"minfill{self.min_fill_fraction:g}",
            f"exitadv{self.exit_adverse_cents:g}c",
        ]
        if self.touch_fill_probability is not None:
            parts.append(f"touchp{self.touch_fill_probability:g}")
        if self.random_seed is not None:
            parts.append(f"seed{self.random_seed}")
        return "|".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay selected TQQQ limit orders under stricter fill-through and partial-fill assumptions."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--strategy-label", default="")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", default="1,2,3,5")
    parser.add_argument("--entry-participation-pcts", default="100,2,1,0.5,0.25,0.1")
    parser.add_argument("--min-fill-fractions", default="1.0,0.5,0.25")
    parser.add_argument("--exit-adverse-cents", default="0,3")
    parser.add_argument(
        "--touch-fill-probs",
        default="",
        help="Optional probabilities for filling a touched-but-not-traded-through limit bar. Empty keeps deterministic mode.",
    )
    parser.add_argument(
        "--random-seeds",
        default="17,29,43,71,101,131,173,211,257,307",
        help="Seeds used when --touch-fill-probs is provided.",
    )
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=8)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders, parse_dates=["signal_time"])
    orders["session_date"] = orders["session_date"].astype(str)
    orders = orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)

    touch_fill_probs = parse_float_csv(args.touch_fill_probs)
    random_seeds = parse_int_csv(args.random_seeds) if touch_fill_probs else []
    scenarios: list[FillScenario] = []
    for fill in parse_float_csv(args.fill_through_cents):
        for participation in parse_float_csv(args.entry_participation_pcts):
            for min_fill in parse_float_csv(args.min_fill_fractions):
                for exit_adv in parse_float_csv(args.exit_adverse_cents):
                    if touch_fill_probs:
                        for touch_prob in touch_fill_probs:
                            for seed in random_seeds:
                                scenarios.append(FillScenario(fill, participation, min_fill, exit_adv, touch_prob, seed))
                    else:
                        scenarios.append(FillScenario(fill, participation, min_fill, exit_adv))

    rows: list[dict[str, Any]] = []
    scenario_trades: dict[str, list[dict[str, Any]]] = {}
    for scenario in scenarios:
        trades, fill_audit = replay_orders(orders, sessions, args, scenario)
        metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
        row = {
            "scenario_key": scenario.key,
            "fill_through_cents": scenario.fill_through_cents,
            "entry_participation_pct": scenario.entry_participation_pct,
            "min_fill_fraction": scenario.min_fill_fraction,
            "exit_adverse_cents": scenario.exit_adverse_cents,
            "touch_fill_probability": scenario.touch_fill_probability,
            "random_seed": scenario.random_seed,
            "source_orders": int(len(orders)),
            **fill_audit,
            **flatten_metrics(metrics),
        }
        row.update(pass_flags(row, args))
        rows.append(row)
        scenario_trades[scenario.key] = trades

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "limit_fill_manufacturing_summary.csv"
    summary_json = args.out_dir / "limit_fill_manufacturing_summary.json"
    report_path = args.out_dir / "limit_fill_manufacturing_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = str(row["scenario_key"])
        path = args.out_dir / f"{safe_name(key)}_trades.csv"
        write_rows(path, scenario_trades[key])
        trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "strategy_label": args.strategy_label or args.orders.parent.name,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "scenarios": len(rows),
        "audit": {
            "uses_selected_orders_without_retraining": True,
            "fill_search_starts_signal_index_plus_one": True,
            "fill_through_is_deterministic_queue_proxy": True,
            "partial_fill_uses_fill_bar_volume_cap": True,
            "stochastic_touch_fill_enabled": bool(touch_fill_probs),
            "touch_fill_probs": touch_fill_probs,
            "random_seeds": random_seeds,
            "daily_stop_applied_to_replayed_pnl": True,
            "no_future_function_added": True,
        },
        "top_rows": rows[:20],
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


def replay_orders(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
    scenario: FillScenario,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    attempted = 0
    filled_orders = 0
    missed_no_touch = 0
    skipped_liquidity = 0
    blocked_overlap = 0
    partial_fills = 0
    desired_total = 0
    filled_total = 0
    fill_volume_total = 0.0
    trade_through_fills = 0
    stochastic_touch_fills = 0
    stochastic_touch_rejections = 0
    missed_after_touch = 0
    rng = random.Random(scenario.random_seed) if scenario.touch_fill_probability is not None else None

    for session_date, group in orders.groupby("session_date", sort=True):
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
            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                blocked_overlap += 1
                continue
            result = simulate_order(session, order, args, scenario, equity, daily_net, rng)
            stochastic_touch_rejections += int(result.get("stochastic_touch_rejections", 0))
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
            trade = result["trade"]
            filled_orders += 1
            desired_total += int(trade["desired_shares"])
            filled_total += int(trade["shares"])
            fill_volume_total += float(trade["fill_bar_volume"])
            if int(trade["shares"]) < int(trade["desired_shares"]):
                partial_fills += 1
            if str(trade.get("fill_reason", "")) == "stochastic_touch":
                stochastic_touch_fills += 1
            else:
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
        "filled_orders": filled_orders,
        "trade_through_fill_orders": trade_through_fills,
        "stochastic_touch_fill_orders": stochastic_touch_fills,
        "missed_no_touch_orders": missed_no_touch,
        "missed_after_touch_orders": missed_after_touch,
        "stochastic_touch_rejections": stochastic_touch_rejections,
        "skipped_liquidity_orders": skipped_liquidity,
        "blocked_overlap_orders": blocked_overlap,
        "unclassified_orders": attempted
        - filled_orders
        - missed_no_touch
        - missed_after_touch
        - skipped_liquidity
        - blocked_overlap,
        "partial_fill_orders": partial_fills,
        "desired_shares_total": desired_total,
        "filled_shares_total": filled_total,
        "avg_fill_fraction": round(avg_fill_fraction, 6),
        "avg_fill_bar_participation_used": round(avg_participation_used, 6),
    }


def simulate_order(
    session: Any,
    order: dict[str, Any],
    args: argparse.Namespace,
    scenario: FillScenario,
    equity_before: float,
    daily_net: float,
    rng: random.Random | None,
) -> dict[str, Any]:
    side = str(order["side"])
    limit_price = float(order["limit_price"])
    signal_index = int(order["signal_index"])
    timeout = int(order["entry_timeout_bars"])
    fill_index: int | None = None
    fill_reason = "trade_through"
    fill_through = scenario.fill_through_per_share
    touched_without_fill = False
    stochastic_touch_rejections = 0
    for index in range(signal_index + 1, min(len(session), signal_index + timeout + 1)):
        low = float(session.low[index])
        high = float(session.high[index])
        if side == "long" and low <= limit_price - fill_through:
            fill_index = index
            fill_reason = "trade_through"
            break
        if side == "short" and high >= limit_price + fill_through:
            fill_index = index
            fill_reason = "trade_through"
            break
        touch_hit = (side == "long" and low <= limit_price) or (side == "short" and high >= limit_price)
        if scenario.touch_fill_probability is not None and touch_hit:
            touched_without_fill = True
            if rng is not None and rng.random() < max(0.0, min(1.0, scenario.touch_fill_probability)):
                fill_index = index
                fill_reason = "stochastic_touch"
                break
            stochastic_touch_rejections += 1
    if fill_index is None:
        return {
            "status": "missed_after_touch" if touched_without_fill else "missed_no_touch",
            "stochastic_touch_rejections": stochastic_touch_rejections,
        }

    commission_side = float(args.commission_per_share_side)
    commission_per_share = 2.0 * commission_side
    stop_distance = float(order["wf_stop_per_share"])
    remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net)
    max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(limit_price + commission_side, 1e-9))
    position_scale = float(order.get("wf_position_scale", order.get("position_scale", 1.0)))
    if not math.isfinite(position_scale):
        position_scale = 1.0
    desired_shares = math.floor(max(0, min(max_risk_shares, max_capital_shares)) * max(0.0, position_scale))
    if desired_shares <= 0:
        return {
            "status": "skipped_liquidity",
            "desired_shares": desired_shares,
            "filled_shares": 0,
            "fill_bar_volume": float(session.volume[fill_index]) if session.volume is not None else 0.0,
            "stochastic_touch_rejections": stochastic_touch_rejections,
        }

    fill_bar_volume = float(session.volume[fill_index]) if session.volume is not None else float("inf")
    if not math.isfinite(fill_bar_volume) or fill_bar_volume < 0:
        fill_bar_volume = 0.0
    max_liquidity_shares = desired_shares if scenario.entry_participation_pct >= 100 else math.floor(
        fill_bar_volume * max(0.0, scenario.entry_participation_rate)
    )
    filled_shares = max(0, min(desired_shares, max_liquidity_shares))
    fill_fraction = filled_shares / desired_shares if desired_shares else 0.0
    if filled_shares <= 0 or fill_fraction + 1e-12 < scenario.min_fill_fraction:
        return {
            "status": "skipped_liquidity",
            "desired_shares": desired_shares,
            "filled_shares": filled_shares,
            "fill_bar_volume": fill_bar_volume,
            "stochastic_touch_rejections": stochastic_touch_rejections,
        }

    target_distance = float(order["wf_target_per_share"])
    max_exit_index = min(len(session) - 1, fill_index + int(order["wf_max_hold_minutes"]))
    failure_minutes = int(order["wf_failure_exit_minutes"])
    failure_min_favorable = float(order["wf_failure_min_favorable"])
    lock_trigger = float(order["wf_lock_trigger"])
    lock_profit = float(order["wf_lock_profit"])
    trail_start = float(order["wf_trail_start"])
    trail_distance = float(order["wf_trail_distance"])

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

    stressed_exit = exit_price
    if scenario.exit_adverse_per_share:
        stressed_exit = exit_price - scenario.exit_adverse_per_share if side == "long" else exit_price + scenario.exit_adverse_per_share
    gross_per_share = stressed_exit - limit_price if side == "long" else limit_price - stressed_exit
    net_per_share = gross_per_share - commission_per_share
    net_pnl = net_per_share * filled_shares
    equity_after = equity_before + net_pnl
    return {
        "status": "filled",
        "trade": {
            "strategy_key": f"limit_fill_manufacturing|{scenario.key}",
            "session_date": str(order["session_date"]),
            "motif": str(order["motif"]),
            "side": side,
            "entry_index": fill_index,
            "exit_index": exit_index,
            "entry_time": session.timestamp[fill_index],
            "exit_time": session.timestamp[exit_index],
            "entry": round(limit_price, 6),
            "fill_reason": fill_reason,
            "raw_exit": round(exit_price, 6),
            "exit": round(stressed_exit, 6),
            "stop": round(active_stop, 6),
            "target": round(target, 6),
            "gross_per_share": round(gross_per_share, 6),
            "commission_per_share": round(commission_per_share, 6),
            "net_per_share": round(net_per_share, 6),
            "desired_shares": desired_shares,
            "shares": filled_shares,
            "fill_fraction": round(fill_fraction, 6),
            "fill_bar_volume": round(fill_bar_volume, 6),
            "fill_bar_participation_used": round(filled_shares / fill_bar_volume, 8) if fill_bar_volume else 0.0,
            "notional": round(limit_price * filled_shares, 2),
            "equity_before": round(equity_before, 6),
            "equity_after": round(equity_after, 6),
            "net_pnl": round(net_pnl, 6),
            "outcome": outcome,
            "hold_minutes": max(0, exit_index - fill_index),
            "signal_index": signal_index,
            "signal_time": order.get("signal_time", ""),
            "entry_timeout_bars": timeout,
            "wf_fold": order.get("wf_fold", ""),
            "wf_position_scale": order.get("wf_position_scale", order.get("position_scale", 1.0)),
            "wf_ext_meta_score": order.get("wf_ext_meta_score", ""),
            "wf_ext_meta_threshold": order.get("wf_ext_meta_threshold", ""),
            "wf_ext_size_policy": order.get("wf_ext_size_policy", ""),
            "scenario_key": scenario.key,
            "touch_fill_probability": scenario.touch_fill_probability,
            "random_seed": scenario.random_seed,
        },
        "stochastic_touch_rejections": stochastic_touch_rejections,
    }


def summarize_scopes(
    trades: list[dict[str, Any]],
    split_date: str,
    recent_start: date,
    initial_capital: float,
) -> dict[str, dict[str, Any]]:
    return {
        "all": summarize_rows(trades, initial_capital),
        "validation": summarize_rows([trade for trade in trades if str(trade["session_date"]) >= split_date], initial_capital),
        "recent": summarize_rows(
            [trade for trade in trades if date.fromisoformat(str(trade["session_date"])) >= recent_start],
            initial_capital,
        ),
    }


def summarize_rows(rows: list[dict[str, Any]], initial_capital: float) -> dict[str, Any]:
    if not rows:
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
    pnl = [float(row["net_pnl"]) for row in rows]
    net_per_share = [float(row["net_per_share"]) for row in rows]
    wins = [value for value in pnl if value > 0]
    losses = [value for value in pnl if value <= 0]
    gross_profit = sum(wins)
    gross_loss = -sum(losses)
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = -sum(losses) / len(losses) if losses else 0.0
    daily: dict[str, float] = defaultdict(float)
    peak = initial_capital
    max_drawdown = 0.0
    for row in rows:
        daily[str(row["session_date"])] += float(row["net_pnl"])
        equity_after = float(row["equity_after"])
        peak = max(peak, equity_after)
        max_drawdown = min(max_drawdown, equity_after - peak)
    outcomes = Counter(str(row["outcome"]) for row in rows)
    partial = sum(1 for row in rows if int(row["shares"]) < int(row["desired_shares"]))
    return {
        "trades": len(rows),
        "win_rate": len(wins) / len(rows),
        "avg_net_per_share": sum(net_per_share) / len(net_per_share),
        "total_net_pnl": sum(pnl),
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else (999999.0 if wins else 0.0),
        "payoff_ratio": avg_win / avg_loss if avg_loss else (999999.0 if wins else 0.0),
        "max_drawdown": max_drawdown,
        "worst_day": min([0.0, *daily.values()]),
        "avg_shares": sum(int(row["shares"]) for row in rows) / len(rows),
        "avg_fill_fraction": sum(float(row["fill_fraction"]) for row in rows) / len(rows),
        "partial_fill_pct": partial / len(rows),
        "target_exit_pct": outcomes.get("target", 0) / len(rows),
        "stop_exit_pct": (
            outcomes.get("stop", 0) + outcomes.get("stop_gap_open", 0) + outcomes.get("ambiguous_stop", 0)
        )
        / len(rows),
        "time_exit_pct": outcomes.get("time_exit", 0) / len(rows),
    }


def flatten_metrics(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for prefix, row in metrics.items():
        for key, value in row.items():
            out[f"{prefix}_{key}"] = round(value, 6) if isinstance(value, float) else value
    return out


def pass_flags(row: dict[str, Any], args: argparse.Namespace) -> dict[str, bool]:
    flags = {
        "pass_validation_trades": int(row["validation_trades"]) >= int(args.min_validation_trades),
        "pass_validation_win": float(row["validation_win_rate"]) >= float(args.target_win_rate),
        "pass_validation_pnl": float(row["validation_total_net_pnl"]) > 0.0,
        "pass_validation_worst_day": float(row["validation_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6,
        "pass_recent_pnl": float(row["recent_total_net_pnl"]) > 0.0,
    }
    flags["manufacturing_pass"] = all(flags.values())
    return flags


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_net = float(row["validation_total_net_pnl"])
    validation_dd = abs(float(row["validation_max_drawdown"]))
    missed_orders = int(row.get("missed_no_touch_orders", 0)) + int(row.get("missed_after_touch_orders", 0))
    return (
        bool(row["manufacturing_pass"]),
        int(row["validation_trades"]) >= 50,
        validation_net / max(validation_dd, 1.0),
        validation_net,
        float(row["recent_total_net_pnl"]),
        -missed_orders,
        -float(row["skipped_liquidity_orders"]),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Limit Fill Manufacturing Stress",
        "",
        "## Summary",
        "",
        f"- strategy label: `{summary['strategy_label']}`",
        f"- scenarios: {summary['scenarios']}",
        f"- no future function added: `{summary['audit']['no_future_function_added']}`",
        f"- selected orders only, no retraining: `{summary['audit']['uses_selected_orders_without_retraining']}`",
        f"- stochastic touch-fill enabled: `{summary['audit']['stochastic_touch_fill_enabled']}`",
        "",
        "| rank | scenario | filled | through | touch fills | missed no touch | missed after touch | touch rejects | blocked | liquidity skips | partial | avg fill | validation trades | validation win | validation net | validation DD | recent net | pass |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for index, row in enumerate(summary["top_rows"], start=1):
        lines.append(
            f"| {index} | `{row['scenario_key']}` | {row['filled_orders']} | "
            f"{row.get('trade_through_fill_orders', 0)} | {row.get('stochastic_touch_fill_orders', 0)} | "
            f"{row['missed_no_touch_orders']} | {row.get('missed_after_touch_orders', 0)} | "
            f"{row.get('stochastic_touch_rejections', 0)} | {row['blocked_overlap_orders']} | "
            f"{row['skipped_liquidity_orders']} | "
            f"{row['partial_fill_orders']} | {row['avg_fill_fraction']:.1%} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | {row['manufacturing_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Fill search starts at `signal_index + 1`, matching the causal limit-entry backtest.",
            "- `fill_through_cents` is a deterministic proxy for queue priority: the bar must trade through the limit by that amount.",
            "- If stochastic touch-fill is enabled, touched-but-not-traded-through bars can fill with the configured probability and seed.",
            "- `entry_participation_pct` caps filled shares at a percentage of the fill bar's reported 1m volume.",
            "- `min_fill_fraction` skips the order when the available fill is too small to be operationally meaningful.",
            "- The replay keeps chronological blocking: a filled partial order can still block later signals until its exit.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    if summary["trade_files"]:
        lines.append("")
        lines.append("## Top Trade Files")
        lines.append("")
        for key, value in summary["trade_files"].items():
            lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_")


if __name__ == "__main__":
    raise SystemExit(main())
