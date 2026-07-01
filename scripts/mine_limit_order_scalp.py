from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from datetime import date, timedelta
from itertools import product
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

from nugget.strategy_research import (  # noqa: E402
    COMMISSION_PER_SIDE,
    POINT_VALUE,
    Trade,
    apply_daily_floating_loss_cap,
    load_rth_sessions,
    round_to_tick,
)
from mine_scalp_motifs import split_sessions_by_date  # noqa: E402
from stress_scalp_execution import scenario_row, write_stress_trades  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_limit_order_miner"
ROUND_TRIP_COMMISSION = COMMISSION_PER_SIDE * 2
SPLIT_AT = "2026-01-01"

TIME_WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("post_open", 575, 630),
    ("morning", 590, 690),
    ("lunch", 690, 810),
    ("afternoon", 720, 920),
    ("late", 780, 920),
    ("all", 575, 920),
)

SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "name": "limit_baseline",
        "through_ticks": 0,
        "slippage_ticks_per_side": 0,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "queue_1tick",
        "through_ticks": 1,
        "slippage_ticks_per_side": 1,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "no_same_bar",
        "through_ticks": 0,
        "slippage_ticks_per_side": 0,
        "entry_delay_bars": 0,
        "no_same_bar_exit": True,
        "stop_gap_to_open": False,
    },
    {
        "name": "queue_2tick",
        "through_ticks": 2,
        "slippage_ticks_per_side": 2,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "full_conservative",
        "through_ticks": 1,
        "slippage_ticks_per_side": 1,
        "entry_delay_bars": 0,
        "no_same_bar_exit": True,
        "stop_gap_to_open": True,
    },
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine MNQ scalp ideas that wait for a limit-order pullback instead of chasing next-bar market entry."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reuse-orders", action="store_true")
    parser.add_argument("--entry-start-minute", type=int, default=575)
    parser.add_argument("--entry-cutoff-minute", type=int, default=920)
    parser.add_argument("--min-signals", type=int, default=140)
    parser.add_argument("--min-all-trades", type=int, default=120)
    parser.add_argument("--min-validation-trades", type=int, default=35)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--review-min-win-rate", type=float, default=0.52)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--max-stop-points", type=float, default=32.0)
    parser.add_argument("--max-hold-minutes", type=int, default=5)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--realized-daily-loss-limit", type=float, default=65.0)
    parser.add_argument("--max-trades-per-day", type=int, default=2)
    parser.add_argument("--top-bases", type=int, default=0)
    parser.add_argument("--motif-filter", choices=("trend_pullback_limit", "snapback_limit"))
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders_path = args.out_dir / "mnq_limit_order_signals.csv"
    if args.reuse_orders and orders_path.exists():
        orders = pd.read_csv(orders_path)
    else:
        orders = build_limit_orders(
            sessions,
            entry_start_minute=args.entry_start_minute,
            entry_cutoff_minute=args.entry_cutoff_minute,
        )
        orders.to_csv(orders_path, index=False)

    base_specs = build_base_specs(orders, min_signals=args.min_signals)
    if args.motif_filter:
        base_specs = [spec for spec in base_specs if spec["motif"] == args.motif_filter]
    if args.top_bases > 0:
        base_specs = rank_base_specs_for_prefilter(orders, sessions, base_specs, args)[: args.top_bases]
    bracket_params = build_bracket_params(
        max_stop_points=args.max_stop_points,
        max_hold_minutes=args.max_hold_minutes,
    )

    rows: list[dict[str, Any]] = []
    total = len(base_specs) * len(bracket_params)
    evaluated = 0
    best_trades: dict[str, list[Trade]] = {}
    best_key: tuple[Any, ...] | None = None
    for base_index, base_spec in enumerate(base_specs, start=1):
        selected = apply_base_spec(orders, base_spec)
        if len(selected) < args.min_signals:
            continue
        grouped = group_orders(selected)
        for params in bracket_params:
            evaluated += 1
            if evaluated == 1 or evaluated % 500 == 0:
                print(
                    f"limit-order scalp {evaluated}/{total} "
                    f"(base {base_index}/{len(base_specs)}, signals={len(selected)})",
                    flush=True,
                )
            candidate = candidate_params(base_spec, params, args, len(selected))
            scenario_metrics: dict[str, dict[str, Any]] = {}
            scenario_trades: dict[str, list[Trade]] = {}
            for scenario in SCENARIOS:
                trades = backtest_limit_orders(
                    grouped,
                    sessions,
                    candidate,
                    scenario,
                    max_daily_floating_loss=args.max_daily_floating_loss,
                    realized_daily_loss_limit=args.realized_daily_loss_limit,
                    max_trades_per_day=args.max_trades_per_day,
                )
                scenario_trades[scenario["name"]] = trades
                scenario_metrics[scenario["name"]] = scenario_row(scenario, trades, split_date, recent_start)
            row = combined_row(candidate, scenario_metrics, args)
            rows.append(row)
            key = sort_key(row)
            if best_key is None or key > best_key:
                best_key = key
                best_trades = scenario_trades

    rows.sort(key=sort_key, reverse=True)
    candidates_path = args.out_dir / "mnq_limit_order_candidates.csv"
    write_rows(candidates_path, rows)

    trades_path = args.out_dir / "mnq_limit_order_top_trades.csv"
    if rows:
        top = rows[0]
        selected = apply_base_spec(orders, base_spec_from_candidate(top))
        grouped = group_orders(selected)
        top_trades = {}
        for scenario in SCENARIOS:
            top_trades[scenario["name"]] = backtest_limit_orders(
                grouped,
                sessions,
                top,
                scenario,
                max_daily_floating_loss=args.max_daily_floating_loss,
                realized_daily_loss_limit=args.realized_daily_loss_limit,
                max_trades_per_day=args.max_trades_per_day,
            )
        write_stress_trades(trades_path, top_trades)
    elif best_trades:
        write_stress_trades(trades_path, best_trades)

    summary = {
        "data": str(args.data),
        "sessions": len(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "orders": len(orders),
        "base_specs": len(base_specs),
        "bracket_params": len(bracket_params),
        "tested_candidates": len(rows),
        "formal_robust_passes": sum(1 for row in rows if row["formal_robust_pass"]),
        "review_robust_passes": sum(1 for row in rows if row["review_robust_pass"]),
        "full_conservative_formal_passes": sum(1 for row in rows if row["full_conservative_formal_pass"]),
        "full_conservative_positive_rows": sum(1 for row in rows if row["positive_full_conservative"]),
        "all_scenario_positive_rows": sum(1 for row in rows if row["positive_all_scenarios"]),
        "target": {
            "entry_start_minute": args.entry_start_minute,
            "entry_cutoff_minute": args.entry_cutoff_minute,
            "min_signals": args.min_signals,
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "review_min_win_rate": args.review_min_win_rate,
            "target_avg_net_pnl": args.target_avg_net_pnl,
            "max_stop_points": args.max_stop_points,
            "max_hold_minutes": args.max_hold_minutes,
            "max_daily_floating_loss": args.max_daily_floating_loss,
            "realized_daily_loss_limit": args.realized_daily_loss_limit,
            "max_trades_per_day": args.max_trades_per_day,
            "motif_filter": args.motif_filter,
            "round_trip_commission": ROUND_TRIP_COMMISSION,
        },
        "top_candidates": rows[:20],
        "output_files": {
            "orders": str(orders_path),
            "candidates": str(candidates_path),
            "top_trades": str(trades_path),
            "report": str(args.out_dir / "mnq_limit_order_report.md"),
        },
    }
    summary_path = args.out_dir / "mnq_limit_order_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_dir / "mnq_limit_order_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_limit_orders(
    sessions: dict[str, Any],
    *,
    entry_start_minute: int,
    entry_cutoff_minute: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for session_date, session in sessions.items():
        for index in range(35, len(session) - 2):
            minute = int(session.minute[index])
            if minute < entry_start_minute or minute >= entry_cutoff_minute:
                continue
            add_trend_pullback_limits(rows, seen, session_date, session, index)
            add_snapback_limits(rows, seen, session_date, session, index)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "base_key"]).reset_index(drop=True)


def add_trend_pullback_limits(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
) -> None:
    close = float(session.close[index])
    ema9 = safe_value(session.ema[9], index)
    ema21 = safe_value(session.ema[21], index)
    ema34 = safe_value(session.ema[34], index)
    vwap = safe_value(session.vwap, index)
    prev10 = previous_move(session, index, 10)
    session_move = close - float(session.open[0])
    volume_ratio = safe_value(session.volume_ratio_20, index)
    if volume_ratio < 1.0:
        return
    current_open = float(session.open[index])
    prior_high_5 = max_value(session.high, max(0, index - 5), index)
    prior_low_5 = min_value(session.low, max(0, index - 5), index)
    long_impulse = close >= prior_high_5 and close > current_open
    short_impulse = close <= prior_low_5 and close < current_open
    if not long_impulse and not short_impulse:
        return
    for anchor_name, anchor_value in (("ema21", ema21), ("vwap", vwap)):
        if not math.isfinite(anchor_value):
            continue
        for move_points, min_session_move, offset_points, timeout in product(
            (24.0, 32.0),
            (0.0, 48.0),
            (0.0, 2.0),
            (2, 3),
        ):
            variant = (
                f"{anchor_name}_prev10{move_points:g}_session{min_session_move:g}_"
                f"off{offset_points:g}_timeout{timeout}"
            )
            if (
                long_impulse
                and
                ema9 >= ema21 >= ema34
                and prev10 >= move_points
                and session_move >= min_session_move
            ):
                limit_price = anchor_value + offset_points
                if close >= limit_price + 4.0:
                    add_order(
                        rows,
                        seen,
                        "trend_pullback_limit",
                        "long",
                        variant,
                        session_date,
                        session,
                        index,
                        limit_price,
                        timeout,
                    )
            if (
                short_impulse
                and
                ema9 <= ema21 <= ema34
                and prev10 <= -move_points
                and session_move <= -min_session_move
            ):
                limit_price = anchor_value - offset_points
                if close <= limit_price - 4.0:
                    add_order(
                        rows,
                        seen,
                        "trend_pullback_limit",
                        "short",
                        variant,
                        session_date,
                        session,
                        index,
                        limit_price,
                        timeout,
                    )


def add_snapback_limits(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
) -> None:
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    for lookback, move_points, wick_points, offset_points, timeout in product(
        (5,),
        (24.0, 36.0, 48.0),
        (4.0, 8.0),
        (0.0, 2.0, 4.0),
        (2, 3),
    ):
        if index < lookback:
            continue
        move = current_close - float(session.close[index - lookback])
        if (
            move >= move_points
            and safe_value(session.upper_wick, index) >= wick_points
            and current_close <= current_open
        ):
            variant = (
                f"lb{lookback}_move{move_points:g}_wick{wick_points:g}_"
                f"off{offset_points:g}_timeout{timeout}"
            )
            add_order(
                rows,
                seen,
                "snapback_limit",
                "short",
                variant,
                session_date,
                session,
                index,
                current_close + offset_points,
                timeout,
            )
        if (
            move <= -move_points
            and safe_value(session.lower_wick, index) >= wick_points
            and current_close >= current_open
        ):
            variant = (
                f"lb{lookback}_move{move_points:g}_wick{wick_points:g}_"
                f"off{offset_points:g}_timeout{timeout}"
            )
            add_order(
                rows,
                seen,
                "snapback_limit",
                "long",
                variant,
                session_date,
                session,
                index,
                current_close - offset_points,
                timeout,
            )


def add_order(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    motif: str,
    side: str,
    variant: str,
    session_date: str,
    session: Any,
    signal_index: int,
    limit_price: float,
    entry_timeout_bars: int,
) -> None:
    limit_price = round_to_tick(limit_price)
    key = (motif, side, variant, session_date, signal_index, limit_price)
    if key in seen:
        return
    seen.add(key)
    rows.append(
        {
            "session_date": session_date,
            "signal_time": session.timestamp[signal_index],
            "signal_index": signal_index,
            "minute": int(session.minute[signal_index]),
            "side": side,
            "motif": motif,
            "variant": variant,
            "base_key": f"{motif}|{side}|{variant}",
            "limit_price": limit_price,
            "entry_timeout_bars": entry_timeout_bars,
            "close": float(session.close[signal_index]),
            "vwap_distance": float(session.close[signal_index]) - safe_value(session.vwap, signal_index),
            "ema_diff": safe_value(session.ema[9], signal_index) - safe_value(session.ema[21], signal_index),
            "volume_ratio": safe_value(session.volume_ratio_20, signal_index),
            "prev_10_move": previous_move(session, signal_index, 10),
            "session_move": float(session.close[signal_index]) - float(session.open[0]),
        }
    )


def build_base_specs(orders: pd.DataFrame, *, min_signals: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if orders.empty:
        return rows
    for base_key, group in orders.groupby("base_key", sort=True):
        for window_name, start_minute, cutoff_minute in TIME_WINDOWS:
            count = int(((group["minute"] >= start_minute) & (group["minute"] < cutoff_minute)).sum())
            if count < min_signals:
                continue
            motif, side, variant = str(base_key).split("|", 2)
            rows.append(
                {
                    "base_key": base_key,
                    "motif": motif,
                    "side": side,
                    "variant": variant,
                    "window_name": window_name,
                    "entry_start_minute": start_minute,
                    "entry_cutoff_minute": cutoff_minute,
                    "signal_count": count,
                }
            )
    return rows


def rank_base_specs_for_prefilter(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    base_specs: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    del orders, sessions, args
    ranked: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for spec in base_specs:
        motif_priority = 1 if spec["motif"] == "snapback_limit" else 0
        window_priority = 1 if spec["window_name"] != "all" else 0
        ranked.append(
            (
                (
                    motif_priority,
                    window_priority,
                    int(spec["signal_count"]),
                    spec["base_key"],
                    spec["window_name"],
                ),
                spec,
            )
        )
    return [spec for _, spec in sorted(ranked, key=lambda item: item[0], reverse=True)]


def parse_base_spec(value: str) -> dict[str, Any]:
    parts = dict(item.split("=", 1) for item in value.split("|") if "=" in item)
    return {
        "base_key": parts["base_key"],
        "motif": parts["motif"],
        "side": parts["side"],
        "variant": parts["variant"],
        "window_name": parts["window_name"],
        "entry_start_minute": int(parts["entry_start_minute"]),
        "entry_cutoff_minute": int(parts["entry_cutoff_minute"]),
        "signal_count": int(parts["signal_count"]),
    }


def base_spec_from_candidate(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "base_key": row["base_key"],
        "motif": row["motif"],
        "side": row["side"],
        "variant": row["variant"],
        "window_name": row["window_name"],
        "entry_start_minute": int(row["entry_start_minute"]),
        "entry_cutoff_minute": int(row["entry_cutoff_minute"]),
        "signal_count": int(row["signal_count"]),
    }


def base_spec_text(spec: dict[str, Any]) -> str:
    return "|".join(
        [
            f"base_key={spec['base_key']}",
            f"motif={spec['motif']}",
            f"side={spec['side']}",
            f"variant={spec['variant']}",
            f"window_name={spec['window_name']}",
            f"entry_start_minute={int(spec['entry_start_minute'])}",
            f"entry_cutoff_minute={int(spec['entry_cutoff_minute'])}",
            f"signal_count={int(spec['signal_count'])}",
        ]
    )


def apply_base_spec(orders: pd.DataFrame, spec: dict[str, Any]) -> pd.DataFrame:
    return orders[
        (orders["base_key"] == spec["base_key"])
        & (orders["minute"] >= int(spec["entry_start_minute"]))
        & (orders["minute"] < int(spec["entry_cutoff_minute"]))
    ].sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def group_orders(orders: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    if orders.empty:
        return grouped
    for session_date, group in orders.groupby("session_date", sort=True):
        grouped[str(session_date)] = group.sort_values(["signal_index", "limit_price"]).to_dict("records")
    return grouped


def build_bracket_params(*, max_stop_points: float, max_hold_minutes: int) -> list[dict[str, Any]]:
    rows = []
    for target_points, stop_points, max_hold in product(
        (8.0, 12.0, 16.0, 20.0, 24.0, 32.0),
        (12.0, 16.0, 20.0, 24.0, 32.0),
        tuple(value for value in (1, 2, 3, 5) if value <= max_hold_minutes),
    ):
        if stop_points > max_stop_points:
            continue
        if target_points / stop_points < 0.5:
            continue
        rows.append(
            {
                "target_points": target_points,
                "stop_points": stop_points,
                "max_hold_minutes": max_hold,
                "target_stop_ratio": round(target_points / stop_points, 4),
            }
        )
    return rows


def candidate_params(
    base_spec: dict[str, Any],
    params: dict[str, Any],
    args: argparse.Namespace,
    signal_count: int,
) -> dict[str, Any]:
    filter_key = (
        f"limit_order_scalp|{base_spec['base_key']}|{base_spec['window_name']}|"
        f"target={params['target_points']}|stop={params['stop_points']}|hold={params['max_hold_minutes']}"
    )
    return {
        "filter_key": filter_key,
        "base_spec": base_spec_text({**base_spec, "signal_count": signal_count}),
        "base_key": base_spec["base_key"],
        "motif": base_spec["motif"],
        "variant": base_spec["variant"],
        "side": base_spec["side"],
        "window_name": base_spec["window_name"],
        "entry_start_minute": int(base_spec["entry_start_minute"]),
        "entry_cutoff_minute": int(base_spec["entry_cutoff_minute"]),
        "signal_count": signal_count,
        "target_points": params["target_points"],
        "stop_points": params["stop_points"],
        "max_hold_minutes": params["max_hold_minutes"],
        "target_stop_ratio": params["target_stop_ratio"],
        "max_daily_floating_loss": args.max_daily_floating_loss,
        "realized_daily_loss_limit": args.realized_daily_loss_limit,
        "max_trades_per_day": args.max_trades_per_day,
    }


def backtest_limit_orders(
    grouped: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
    *,
    max_daily_floating_loss: float,
    realized_daily_loss_limit: float,
    max_trades_per_day: int,
) -> list[Trade]:
    trades: list[Trade] = []
    strategy_key = f"{params['filter_key']}|stress={scenario['name']}"
    for session_date in sorted(grouped):
        session = sessions[session_date]
        session_trades: list[Trade] = []
        last_exit_index = -1
        daily_count = 0
        realized_pnl = 0.0
        for order in grouped[session_date]:
            if daily_count >= max_trades_per_day:
                break
            if realized_daily_loss_limit > 0.0 and realized_pnl <= -realized_daily_loss_limit:
                break
            if int(order["signal_index"]) <= last_exit_index:
                continue
            trade = simulate_limit_trade(session, session_date, order, params, scenario, strategy_key)
            if trade is None:
                continue
            if trade.entry_index <= last_exit_index:
                continue
            session_trades.append(trade)
            last_exit_index = trade.exit_index
            daily_count += 1
            realized_pnl += trade.net_pnl
        if max_daily_floating_loss > 0.0 and session_trades:
            session_trades = apply_daily_floating_loss_cap(session, session_trades, max_daily_floating_loss)
        trades.extend(session_trades)
    return sorted(trades, key=lambda trade: (trade.session_date, trade.entry_index, trade.exit_index))


def simulate_limit_trade(
    session: Any,
    session_date: str,
    order: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
    strategy_key: str,
) -> Trade | None:
    side = str(order["side"])
    signal_index = int(order["signal_index"])
    timeout = int(order["entry_timeout_bars"])
    limit_price = round_to_tick(float(order["limit_price"]))
    through_points = int(scenario["through_ticks"]) * 0.25
    fill_index: int | None = None
    fill_start = signal_index + 1
    fill_end = min(len(session) - 1, signal_index + timeout)
    for index in range(fill_start, fill_end + 1):
        if side == "long" and float(session.low[index]) <= limit_price - through_points:
            fill_index = index
            break
        if side == "short" and float(session.high[index]) >= limit_price + through_points:
            fill_index = index
            break
    if fill_index is None:
        return None

    entry = limit_price
    target_points = float(params["target_points"])
    stop_points = float(params["stop_points"])
    if side == "long":
        stop = round_to_tick(entry - stop_points)
        target = round_to_tick(entry + target_points)
    else:
        stop = round_to_tick(entry + stop_points)
        target = round_to_tick(entry - target_points)

    max_exit_index = min(len(session) - 1, fill_index + int(params["max_hold_minutes"]))
    exit_index = max_exit_index
    exit_slippage = float(scenario["slippage_ticks_per_side"]) * 0.25
    exit_price = apply_exit_slippage(float(session.close[max_exit_index]), side, exit_slippage)
    outcome = "time_exit"
    first_check_index = fill_index + 1 if scenario["no_same_bar_exit"] else fill_index
    first_check_index = min(first_check_index, max_exit_index)

    for index in range(first_check_index, max_exit_index + 1):
        open_price = float(session.open[index])
        if scenario["stop_gap_to_open"] and index > fill_index:
            if side == "long" and open_price <= stop:
                exit_index = index
                exit_price = open_price - exit_slippage
                outcome = "stop_gap_open"
                break
            if side == "short" and open_price >= stop:
                exit_index = index
                exit_price = open_price + exit_slippage
                outcome = "stop_gap_open"
                break

        if side == "long":
            stop_hit = float(session.low[index]) <= stop
            target_hit = float(session.high[index]) >= target
        else:
            stop_hit = float(session.high[index]) >= stop
            target_hit = float(session.low[index]) <= target
        if stop_hit and target_hit:
            exit_index = index
            exit_price = apply_exit_slippage(stop, side, exit_slippage)
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = apply_exit_slippage(stop, side, exit_slippage)
            outcome = "stop"
            break
        if target_hit:
            exit_index = index
            exit_price = apply_exit_slippage(target, side, exit_slippage)
            outcome = "target"
            break

    points = exit_price - entry if side == "long" else entry - exit_price
    gross = points * POINT_VALUE
    net = gross - ROUND_TRIP_COMMISSION
    return Trade(
        strategy_key=strategy_key,
        family=f"limit_order_{order['motif']}",
        session_date=session_date,
        entry_index=fill_index,
        exit_index=exit_index,
        side=side,
        entry_time=session.timestamp[fill_index],
        exit_time=session.timestamp[exit_index],
        entry=round(entry, 10),
        exit=round(exit_price, 10),
        stop=stop,
        target=target,
        points=round(points, 10),
        gross_pnl=round(gross, 10),
        commission=ROUND_TRIP_COMMISSION,
        net_pnl=round(net, 10),
        outcome=outcome,
        hold_minutes=max(0, exit_index - fill_index),
    )


def apply_exit_slippage(price: float, side: str, slippage_points: float) -> float:
    if side == "long":
        return price - slippage_points
    return price + slippage_points


def combined_row(
    candidate: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    row = {key: to_native(value) for key, value in candidate.items()}
    scenario_passes = {}
    for name, scenario_metrics in metrics.items():
        prefix_metrics(row, name, scenario_metrics)
        scenario_passes[name] = passes_targets(scenario_metrics, args)

    core_names = ("queue_1tick", "no_same_bar", "queue_2tick")
    all_names = (*core_names, "full_conservative")
    row["formal_robust_pass"] = all(scenario_passes[name] for name in core_names)
    row["full_conservative_formal_pass"] = scenario_passes["full_conservative"]
    row["review_robust_pass"] = review_pass(metrics, args, core_names)
    row["scenario_pass_count"] = sum(1 for passed in scenario_passes.values() if passed)
    row["min_core_avg_net_pnl"] = round(min(float(metrics[name]["all_avg_net_pnl"]) for name in core_names), 4)
    row["min_core_validation_avg_net_pnl"] = round(
        min(float(metrics[name]["validation_avg_net_pnl"]) for name in core_names), 4
    )
    row["min_core_win_rate"] = round(min(float(metrics[name]["all_win_rate"]) for name in core_names), 4)
    row["min_all_scenario_avg_net_pnl"] = round(
        min(float(metrics[name]["all_avg_net_pnl"]) for name in all_names), 4
    )
    row["min_all_scenario_validation_avg_net_pnl"] = round(
        min(float(metrics[name]["validation_avg_net_pnl"]) for name in all_names), 4
    )
    row["min_core_recent_total_net_pnl"] = round(
        min(float(metrics[name]["recent_total_net_pnl"]) for name in core_names), 4
    )
    row["positive_full_conservative"] = (
        float(metrics["full_conservative"]["all_avg_net_pnl"]) > 0
        and float(metrics["full_conservative"]["validation_avg_net_pnl"]) > 0
        and float(metrics["full_conservative"]["recent_total_net_pnl"]) > 0
    )
    row["positive_all_scenarios"] = (
        row["min_all_scenario_avg_net_pnl"] > 0 and row["min_all_scenario_validation_avg_net_pnl"] > 0
    )
    return row


def prefix_metrics(row: dict[str, Any], prefix: str, metrics: dict[str, Any]) -> None:
    for key, value in metrics.items():
        if key in {
            "scenario",
            "slippage_ticks_per_side",
            "entry_delay_bars",
            "no_same_bar_exit",
            "stop_gap_to_open",
        }:
            continue
        row[f"{prefix}_{key}"] = to_native(value)


def passes_targets(metrics: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(metrics["all_trades"]) >= args.min_all_trades
        and int(metrics["validation_trades"]) >= args.min_validation_trades
        and float(metrics["all_win_rate"]) >= args.target_win_rate
        and float(metrics["validation_win_rate"]) >= args.target_win_rate
        and float(metrics["all_avg_net_pnl"]) >= args.target_avg_net_pnl
        and float(metrics["validation_avg_net_pnl"]) >= args.target_avg_net_pnl
    )


def review_pass(
    metrics: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    scenario_names: tuple[str, ...],
) -> bool:
    for name in scenario_names:
        row = metrics[name]
        if int(row["all_trades"]) < args.min_all_trades:
            return False
        if int(row["validation_trades"]) < args.min_validation_trades:
            return False
        if float(row["all_win_rate"]) < args.review_min_win_rate:
            return False
        if float(row["validation_win_rate"]) < args.review_min_win_rate:
            return False
        if float(row["all_avg_net_pnl"]) <= 0:
            return False
        if float(row["validation_avg_net_pnl"]) <= 0:
            return False
    return True


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("full_conservative_formal_pass", False),
        row.get("formal_robust_pass", False),
        row.get("positive_all_scenarios", False),
        row.get("positive_full_conservative", False),
        row.get("review_robust_pass", False),
        row.get("scenario_pass_count", 0),
        row.get("min_all_scenario_avg_net_pnl", -999999.0),
        row.get("min_all_scenario_validation_avg_net_pnl", -999999.0),
        row.get("full_conservative_all_avg_net_pnl", -999999.0),
        row.get("min_core_avg_net_pnl", -999999.0),
        row.get("min_core_recent_total_net_pnl", -999999.0),
    )


def previous_move(session: Any, index: int, lookback: int) -> float:
    previous_index = max(0, index - lookback)
    return float(session.close[index] - session.close[previous_index])


def safe_value(values: Any, index: int) -> float:
    if values is None:
        return 0.0
    value = float(values[index])
    if not math.isfinite(value):
        return 0.0
    return value


def max_value(values: Any, start: int, end: int) -> float:
    return max(float(values[index]) for index in range(start, end))


def min_value(values: Any, start: int, end: int) -> float:
    return min(float(values[index]) for index in range(start, end))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(to_native(row))


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    top = rows[0] if rows else None
    positive_full = next((row for row in rows if row["positive_full_conservative"]), None)
    all_positive = next((row for row in rows if row["positive_all_scenarios"]), None)
    lines = [
        "# MNQ Limit-Order Scalp Miner Report",
        "",
        "## Conclusion",
        "",
        conclusion(summary, top),
        "",
        "This miner tests a different manufacturing process from the prior market-entry scalps: after a trend-pullback or exhaustion signal, it waits for a limit-order touch within a few 1-minute bars, then uses a small bracket.",
        "",
        "## Summary",
        "",
        f"- Limit order signals: {summary['orders']}",
        f"- Base specs: {summary['base_specs']}",
        f"- Bracket params: {summary['bracket_params']}",
        f"- Tested candidates: {summary['tested_candidates']}",
        f"- Path controls: max trades/day={summary['target']['max_trades_per_day']}, realized daily loss limit=${summary['target']['realized_daily_loss_limit']:g}, floating loss cap=${summary['target']['max_daily_floating_loss']:g}",
        f"- Formal robust passes: {summary['formal_robust_passes']}",
        f"- Review robust passes: {summary['review_robust_passes']}",
        f"- Full-conservative formal passes: {summary['full_conservative_formal_passes']}",
        f"- Full-conservative positive rows: {summary['full_conservative_positive_rows']}",
        f"- All-scenario positive rows: {summary['all_scenario_positive_rows']}",
        "",
        "## Top Candidate",
        "",
        format_candidate(top),
        "",
        "## First Full-Conservative Positive Candidate",
        "",
        format_candidate(positive_full),
        "",
        "## First All-Scenario Positive Candidate",
        "",
        format_candidate(all_positive),
        "",
        "## Top 15",
        "",
    ]
    for index, row in enumerate(rows[:15], start=1):
        lines.append(format_compact_candidate(index, row))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is not a pricing problem; it is a manufacturing problem. A limit order reduces chasing risk but adds fill-selection risk: the order may only fill when the pullback is adverse, and a one-tick queue requirement can remove the apparent edge.",
            "",
            "What can break: queue priority, same-bar bracket ordering after fill, and stop gaps after a limit order catches a falling or rising bar. Where hidden convexity lives: the fill/no-fill decision and the bracket are both stopping-time rules.",
            "",
            "## Artifacts",
            "",
            f"- Orders: `{summary['output_files']['orders']}`",
            f"- Candidates: `{summary['output_files']['candidates']}`",
            f"- Top trades: `{summary['output_files']['top_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion(summary: dict[str, Any], top: dict[str, Any] | None) -> str:
    if summary["full_conservative_formal_passes"] > 0:
        return "At least one limit-order scalp survives full-conservative formal replay; inspect it visually before promotion."
    if summary["formal_robust_passes"] > 0:
        return "At least one limit-order scalp survives the core queue/no-same-bar stress gate, but full-conservative replay remains the binding risk."
    if summary["full_conservative_positive_rows"] > 0:
        return "No formal scalp emerges, but some limit-order rows stay positive under full-conservative all/validation/recent replay."
    if top:
        return "The limit-order branch did not produce a deployable scalp; the top row is still a near miss under realistic execution stress."
    return "No limit-order candidates were evaluated."


def format_candidate(row: dict[str, Any] | None) -> str:
    if not row:
        return "- None"
    return "\n".join(
        [
            f"- Filter: `{row['filter_key']}`",
            f"- Signals: {int(row['signal_count'])} | target/stop/hold: {row['target_points']}/{row['stop_points']}/{row['max_hold_minutes']}",
            f"- Flags: formal={row['formal_robust_pass']}, full_conservative_formal={row['full_conservative_formal_pass']}, full_conservative_positive={row['positive_full_conservative']}, all_scenario_positive={row['positive_all_scenarios']}",
            f"- Queue 1tick: {scenario_text(row, 'queue_1tick')}",
            f"- No same-bar: {scenario_text(row, 'no_same_bar')}",
            f"- Queue 2tick: {scenario_text(row, 'queue_2tick')}",
            f"- Full conservative: {scenario_text(row, 'full_conservative')}",
        ]
    )


def format_compact_candidate(index: int, row: dict[str, Any]) -> str:
    return (
        f"- {index}. `{row['base_key']}|{row['window_name']}` target={row['target_points']}/"
        f"stop={row['stop_points']}/hold={row['max_hold_minutes']} "
        f"| formal={row['formal_robust_pass']} full_cons={row['full_conservative_formal_pass']} "
        f"| min_all_avg=${row['min_all_scenario_avg_net_pnl']:.2f} "
        f"full_cons_avg=${float(row['full_conservative_all_avg_net_pnl']):.2f}"
    )


def scenario_text(row: dict[str, Any], prefix: str) -> str:
    return (
        f"{int(row[f'{prefix}_all_trades'])} trades, "
        f"{float(row[f'{prefix}_all_win_rate']):.2%} win, "
        f"${float(row[f'{prefix}_all_avg_net_pnl']):.2f} avg, "
        f"valid {int(row[f'{prefix}_validation_trades'])}/"
        f"{float(row[f'{prefix}_validation_win_rate']):.2%}/"
        f"${float(row[f'{prefix}_validation_avg_net_pnl']):.2f}, "
        f"recent ${float(row[f'{prefix}_recent_total_net_pnl']):.2f}"
    )


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 10)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
