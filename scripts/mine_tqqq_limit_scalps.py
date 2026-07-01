from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict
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

from nugget.strategy_research import RTH_START_MINUTE, load_rth_sessions  # noqa: E402
from mine_tqqq_scalps import (  # noqa: E402
    Trade,
    round_cent,
    summarize,
    to_native,
    validation_split_date,
    write_rows,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_capital20k_goal"

TIME_WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("first30", RTH_START_MINUTE + 5, RTH_START_MINUTE + 30),
    ("first60", RTH_START_MINUTE + 5, RTH_START_MINUTE + 60),
    ("morning", RTH_START_MINUTE + 30, RTH_START_MINUTE + 150),
    ("midday", RTH_START_MINUTE + 90, RTH_START_MINUTE + 240),
    ("late", RTH_START_MINUTE + 240, 950),
    ("all", RTH_START_MINUTE + 5, 950),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine TQQQ 1m limit-entry scalp candidates.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reuse-orders", action="store_true")
    parser.add_argument("--orders-path", type=Path)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--min-signals", type=int, default=220)
    parser.add_argument("--min-all-trades", type=int, default=200)
    parser.add_argument("--min-validation-trades", type=int, default=60)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-payoff-ratio", type=float, default=1.0)
    parser.add_argument(
        "--min-static-payoff-ratio",
        type=float,
        default=1.0,
        help="Minimum static net target/stop ratio kept in the bracket grid.",
    )
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--top-bases", type=int, default=0)
    parser.add_argument("--motif-filter", default="")
    parser.add_argument("--side-filter", default="")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    output_orders_path = args.out_dir / "tqqq_limit_orders.csv"
    orders_path = args.orders_path or output_orders_path
    if args.reuse_orders and orders_path.exists():
        orders = pd.read_csv(orders_path)
    else:
        orders = build_limit_orders(sessions)
        orders.to_csv(output_orders_path, index=False)
        orders_path = output_orders_path

    base_specs = build_base_specs(orders, min_signals=args.min_signals)
    if args.motif_filter:
        allowed = {item.strip() for item in args.motif_filter.split(",") if item.strip()}
        base_specs = [spec for spec in base_specs if spec["motif"] in allowed]
    if args.side_filter:
        allowed = parse_csv_arg(args.side_filter)
        base_specs = [spec for spec in base_specs if spec["side"] in allowed]
    base_specs = rank_base_specs(base_specs)
    if args.top_bases > 0:
        base_specs = base_specs[: args.top_bases]
    brackets = build_brackets(args.commission_per_share_side, min_static_payoff_ratio=args.min_static_payoff_ratio)

    rows: list[dict[str, Any]] = []
    best_trades: list[Trade] = []
    best_key: tuple[Any, ...] | None = None
    total = max(1, len(base_specs) * len(brackets))
    evaluated = 0
    for base_index, base in enumerate(base_specs, start=1):
        selected = apply_base_spec(orders, base)
        if len(selected) < args.min_signals:
            continue
        grouped = group_orders(selected)
        for bracket in brackets:
            evaluated += 1
            if evaluated == 1 or evaluated % 1000 == 0:
                print(
                    f"TQQQ limit {evaluated}/{total} base {base_index}/{len(base_specs)} signals={len(selected)}",
                    flush=True,
                )
            candidate = {
                **base,
                **bracket,
                "initial_capital": args.initial_capital,
                "daily_loss_limit": args.daily_loss_limit,
                "commission_per_share_side": args.commission_per_share_side,
                "max_trades_per_day": args.max_trades_per_day,
            }
            trades = backtest_limit_candidate(grouped, sessions, candidate)
            row = candidate_row(candidate, trades, split_date, recent_start, args)
            rows.append(row)
            key = sort_key(row)
            if best_key is None or key > best_key:
                best_key = key
                best_trades = trades

    rows.sort(key=sort_key, reverse=True)
    candidates_path = args.out_dir / "tqqq_limit_candidates.csv"
    write_rows(candidates_path, rows)

    top_trades_path = args.out_dir / "tqqq_limit_top_trades.csv"
    if rows:
        top = rows[0]
        selected = apply_base_spec(orders, base_spec_from_row(top))
        top_trades = backtest_limit_candidate(group_orders(selected), sessions, top)
        write_rows(top_trades_path, [asdict(trade) for trade in top_trades])
        best_trades = top_trades
    elif best_trades:
        write_rows(top_trades_path, [asdict(trade) for trade in best_trades])

    report_path = args.out_dir / "tqqq_limit_report.md"
    summary = {
        "data": str(args.data),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "orders": len(orders),
        "base_specs": len(base_specs),
        "brackets": len(brackets),
        "tested_candidates": len(rows),
        "formal_passes": sum(1 for row in rows if row["formal_pass"]),
        "goal_shape_passes": sum(
            1
            for row in rows
            if row["all_trades"] > args.min_all_trades
            and row["all_win_rate"] > args.target_win_rate
            and row["all_payoff_ratio"] > args.target_payoff_ratio
            and row["all_worst_day"] >= -args.daily_loss_limit - 1e-6
        ),
        "target": {
            "initial_capital": args.initial_capital,
            "daily_loss_limit": args.daily_loss_limit,
            "commission_per_share_side": args.commission_per_share_side,
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_payoff_ratio": args.target_payoff_ratio,
            "min_static_payoff_ratio": args.min_static_payoff_ratio,
            "max_trades_per_day": args.max_trades_per_day,
            "min_signals": args.min_signals,
            "motif_filter": args.motif_filter,
            "side_filter": args.side_filter,
        },
        "top_candidates": rows[:20],
        "output_files": {
            "orders_source": str(orders_path),
            "orders": str(output_orders_path),
            "candidates": str(candidates_path),
            "top_trades": str(top_trades_path),
            "report": str(report_path),
        },
    }
    (args.out_dir / "tqqq_limit_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(report_path, summary, best_trades)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_limit_orders(sessions: dict[str, Any], event_library: str = "base") -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    session_dates = sorted(sessions)
    if event_library not in {"base", "expanded", "all"}:
        raise ValueError(f"Unknown event_library: {event_library}")
    for session_pos, session_date in enumerate(session_dates):
        session = sessions[session_date]
        prev_session = sessions[session_dates[session_pos - 1]] if session_pos > 0 else None
        prev_stats = previous_session_stats(prev_session)
        for index in range(35, len(session) - 15):
            minute = int(session.minute[index])
            if minute < RTH_START_MINUTE + 5 or minute >= 950:
                continue
            if event_library in {"base", "all"}:
                add_snapback_orders(rows, seen, session_date, session, index)
                add_pullback_orders(rows, seen, session_date, session, index)
            if event_library in {"expanded", "all"}:
                add_vwap_revert_orders(rows, seen, session_date, session, index)
                add_opening_range_sweep_orders(rows, seen, session_date, session, index)
                add_prior_level_sweep_orders(rows, seen, session_date, session, index, prev_stats)
                add_gap_fade_orders(rows, seen, session_date, session, index, prev_stats)
                add_breakout_retest_orders(rows, seen, session_date, session, index)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "base_key"]).reset_index(drop=True)


def add_snapback_orders(rows: list[dict[str, Any]], seen: set[tuple[Any, ...]], session_date: str, session: Any, index: int) -> None:
    open_ = float(session.open[index])
    close = float(session.close[index])
    upper_wick = max(0.0, float(session.high[index]) - max(open_, close))
    lower_wick = max(0.0, min(open_, close) - float(session.low[index]))
    for lookback, move_bps, wick_min, offset, timeout in product(
        (3, 5, 10),
        (15, 25, 40, 60, 80, 120),
        (0.03, 0.06, 0.10, 0.15),
        (0.00, 0.03, 0.06, 0.10, 0.15),
        (1, 2, 3),
    ):
        if index < lookback:
            continue
        move = (close - float(session.close[index - lookback])) / max(float(session.close[index - lookback]), 1e-9)
        threshold = move_bps / 10000.0
        if move >= threshold and upper_wick >= wick_min and close <= open_:
            add_order(
                rows,
                seen,
                "snapback_limit",
                "short",
                f"lb{lookback}_move{move_bps}bp_wick{cents_label(wick_min)}_off{cents_label(offset)}_to{timeout}",
                session_date,
                session,
                index,
                close + offset,
                timeout,
            )
        if move <= -threshold and lower_wick >= wick_min and close >= open_:
            add_order(
                rows,
                seen,
                "snapback_limit",
                "long",
                f"lb{lookback}_move{move_bps}bp_wick{cents_label(wick_min)}_off{cents_label(offset)}_to{timeout}",
                session_date,
                session,
                index,
                close - offset,
                timeout,
            )


def add_pullback_orders(rows: list[dict[str, Any]], seen: set[tuple[Any, ...]], session_date: str, session: Any, index: int) -> None:
    close = float(session.close[index])
    ema9 = float(session.ema[9][index])
    ema21 = float(session.ema[21][index])
    vwap = float(session.vwap[index])
    prev5 = (close - float(session.close[index - 5])) / max(float(session.close[index - 5]), 1e-9)
    prev10 = (close - float(session.close[index - 10])) / max(float(session.close[index - 10]), 1e-9)
    volume_ratio = float(session.volume_ratio_20[index])
    for anchor_name, anchor in (("ema9", ema9), ("vwap", vwap)):
        for move_bps, min_vol, offset, timeout in product(
            (15, 25, 40, 60),
            (0.7, 1.0, 1.3),
            (0.00, 0.03, 0.06, 0.10),
            (1, 2, 3),
        ):
            threshold = move_bps / 10000.0
            if ema9 >= ema21 and prev5 >= threshold and prev10 >= threshold and volume_ratio >= min_vol:
                limit_price = anchor + offset
                if close >= limit_price + 0.08:
                    add_order(
                        rows,
                        seen,
                        "trend_pullback_limit",
                        "long",
                        f"{anchor_name}_move{move_bps}bp_vol{int(min_vol*10)}_off{cents_label(offset)}_to{timeout}",
                        session_date,
                        session,
                        index,
                        limit_price,
                        timeout,
                    )
            if ema9 <= ema21 and prev5 <= -threshold and prev10 <= -threshold and volume_ratio >= min_vol:
                limit_price = anchor - offset
                if close <= limit_price - 0.08:
                    add_order(
                        rows,
                        seen,
                        "trend_pullback_limit",
                        "short",
                        f"{anchor_name}_move{move_bps}bp_vol{int(min_vol*10)}_off{cents_label(offset)}_to{timeout}",
                        session_date,
                        session,
                        index,
                        limit_price,
                        timeout,
                    )


def add_vwap_revert_orders(rows: list[dict[str, Any]], seen: set[tuple[Any, ...]], session_date: str, session: Any, index: int) -> None:
    open_ = float(session.open[index])
    close = float(session.close[index])
    vwap = float(session.vwap[index])
    upper_wick = max(0.0, float(session.high[index]) - max(open_, close))
    lower_wick = max(0.0, min(open_, close) - float(session.low[index]))
    prev3 = (close - float(session.close[index - 3])) / max(float(session.close[index - 3]), 1e-9)
    volume_ratio = float(session.volume_ratio_20[index])
    distance = (close - vwap) / max(close, 1e-9)
    for distance_bps, wick_min, min_vol, offset, timeout in product(
        (40, 70),
        (0.06,),
        (0.7, 1.0),
        (0.00, 0.03, 0.06),
        (1, 2),
    ):
        threshold = distance_bps / 10000.0
        if distance >= threshold and upper_wick >= wick_min and close <= open_ and prev3 >= 0 and volume_ratio >= min_vol:
            add_order(
                rows,
                seen,
                "vwap_revert_limit",
                "short",
                f"dist{distance_bps}bp_wick{cents_label(wick_min)}_vol{int(min_vol*10)}_off{cents_label(offset)}_to{timeout}",
                session_date,
                session,
                index,
                close + offset,
                timeout,
            )
        if distance <= -threshold and lower_wick >= wick_min and close >= open_ and prev3 <= 0 and volume_ratio >= min_vol:
            add_order(
                rows,
                seen,
                "vwap_revert_limit",
                "long",
                f"dist{distance_bps}bp_wick{cents_label(wick_min)}_vol{int(min_vol*10)}_off{cents_label(offset)}_to{timeout}",
                session_date,
                session,
                index,
                close - offset,
                timeout,
            )


def add_opening_range_sweep_orders(rows: list[dict[str, Any]], seen: set[tuple[Any, ...]], session_date: str, session: Any, index: int) -> None:
    minute = int(session.minute[index])
    open_ = float(session.open[index])
    close = float(session.close[index])
    upper_wick = max(0.0, float(session.high[index]) - max(open_, close))
    lower_wick = max(0.0, min(open_, close) - float(session.low[index]))
    for opening_minutes in (30, 60):
        range_end_minute = RTH_START_MINUTE + opening_minutes
        if minute <= range_end_minute:
            continue
        range_end_index = first_index_at_or_after_minute(session, range_end_minute)
        if range_end_index <= 0 or index <= range_end_index:
            continue
        range_high = max(float(value) for value in session.high[:range_end_index])
        range_low = min(float(value) for value in session.low[:range_end_index])
        for break_cents, wick_min, offset, timeout in product(
            (0.06, 0.10),
            (0.06,),
            (0.00, 0.03, 0.06),
            (1, 2),
        ):
            if float(session.high[index]) >= range_high + break_cents and close < range_high and upper_wick >= wick_min:
                add_order(
                    rows,
                    seen,
                    "or_sweep_reject_limit",
                    "short",
                    f"or{opening_minutes}_break{cents_label(break_cents)}_wick{cents_label(wick_min)}_off{cents_label(offset)}_to{timeout}",
                    session_date,
                    session,
                    index,
                    close + offset,
                    timeout,
                )
            if float(session.low[index]) <= range_low - break_cents and close > range_low and lower_wick >= wick_min:
                add_order(
                    rows,
                    seen,
                    "or_sweep_reject_limit",
                    "long",
                    f"or{opening_minutes}_break{cents_label(break_cents)}_wick{cents_label(wick_min)}_off{cents_label(offset)}_to{timeout}",
                    session_date,
                    session,
                    index,
                    close - offset,
                    timeout,
                )


def add_prior_level_sweep_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    prev_stats: dict[str, float] | None,
) -> None:
    if prev_stats is None:
        return
    open_ = float(session.open[index])
    close = float(session.close[index])
    upper_wick = max(0.0, float(session.high[index]) - max(open_, close))
    lower_wick = max(0.0, min(open_, close) - float(session.low[index]))
    prev_high = prev_stats["high"]
    prev_low = prev_stats["low"]
    for break_cents, wick_min, offset, timeout in product(
        (0.06, 0.10),
        (0.06,),
        (0.00, 0.03, 0.06),
        (1, 2),
    ):
        if float(session.high[index]) >= prev_high + break_cents and close < prev_high and upper_wick >= wick_min:
            add_order(
                rows,
                seen,
                "prior_level_sweep_limit",
                "short",
                f"prevhigh_break{cents_label(break_cents)}_wick{cents_label(wick_min)}_off{cents_label(offset)}_to{timeout}",
                session_date,
                session,
                index,
                close + offset,
                timeout,
            )
        if float(session.low[index]) <= prev_low - break_cents and close > prev_low and lower_wick >= wick_min:
            add_order(
                rows,
                seen,
                "prior_level_sweep_limit",
                "long",
                f"prevlow_break{cents_label(break_cents)}_wick{cents_label(wick_min)}_off{cents_label(offset)}_to{timeout}",
                session_date,
                session,
                index,
                close - offset,
                timeout,
            )


def add_gap_fade_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    prev_stats: dict[str, float] | None,
) -> None:
    if prev_stats is None:
        return
    minute = int(session.minute[index])
    if minute >= RTH_START_MINUTE + 90:
        return
    session_open = float(session.open[0])
    prev_close = prev_stats["close"]
    gap = (session_open - prev_close) / max(prev_close, 1e-9)
    close = float(session.close[index])
    for gap_bps, move_bps, offset, timeout in product(
        (70, 120),
        (20,),
        (0.00, 0.03, 0.06),
        (1, 2),
    ):
        gap_threshold = gap_bps / 10000.0
        move_threshold = move_bps / 10000.0
        move_from_open = (close - session_open) / max(session_open, 1e-9)
        if gap >= gap_threshold and move_from_open <= -move_threshold:
            add_order(
                rows,
                seen,
                "gap_fade_limit",
                "short",
                f"gapup{gap_bps}bp_move{move_bps}bp_off{cents_label(offset)}_to{timeout}",
                session_date,
                session,
                index,
                close + offset,
                timeout,
            )
        if gap <= -gap_threshold and move_from_open >= move_threshold:
            add_order(
                rows,
                seen,
                "gap_fade_limit",
                "long",
                f"gapdn{gap_bps}bp_move{move_bps}bp_off{cents_label(offset)}_to{timeout}",
                session_date,
                session,
                index,
                close - offset,
                timeout,
            )


def add_breakout_retest_orders(rows: list[dict[str, Any]], seen: set[tuple[Any, ...]], session_date: str, session: Any, index: int) -> None:
    close = float(session.close[index])
    ema9 = float(session.ema[9][index])
    ema21 = float(session.ema[21][index])
    volume_ratio = float(session.volume_ratio_20[index])
    for lookback in (10, 20):
        if index <= lookback:
            continue
        prior_high = max(float(value) for value in session.high[index - lookback:index])
        prior_low = min(float(value) for value in session.low[index - lookback:index])
        for break_cents, min_vol, offset, timeout in product(
            (0.06, 0.10),
            (1.0,),
            (0.00, 0.03, 0.06),
            (1, 2),
        ):
            if close >= prior_high + break_cents and ema9 >= ema21 and volume_ratio >= min_vol:
                add_order(
                    rows,
                    seen,
                    "breakout_retest_limit",
                    "long",
                    f"lb{lookback}_break{cents_label(break_cents)}_vol{int(min_vol*10)}_off{cents_label(offset)}_to{timeout}",
                    session_date,
                    session,
                    index,
                    prior_high + offset,
                    timeout,
                )
            if close <= prior_low - break_cents and ema9 <= ema21 and volume_ratio >= min_vol:
                add_order(
                    rows,
                    seen,
                    "breakout_retest_limit",
                    "short",
                    f"lb{lookback}_break{cents_label(break_cents)}_vol{int(min_vol*10)}_off{cents_label(offset)}_to{timeout}",
                    session_date,
                    session,
                    index,
                    prior_low - offset,
                    timeout,
                )


def previous_session_stats(prev_session: Any | None) -> dict[str, float] | None:
    if prev_session is None:
        return None
    return {
        "high": max(float(value) for value in prev_session.high),
        "low": min(float(value) for value in prev_session.low),
        "close": float(prev_session.close[-1]),
    }


def first_index_at_or_after_minute(session: Any, minute: int) -> int:
    for index, value in enumerate(session.minute):
        if int(value) >= minute:
            return index
    return len(session)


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
    timeout: int,
) -> None:
    limit_price = round_cent(limit_price)
    key = (motif, side, variant, session_date, signal_index, limit_price)
    if key in seen:
        return
    seen.add(key)
    rows.append(
        {
            "session_date": session_date,
            "signal_index": signal_index,
            "signal_time": session.timestamp[signal_index],
            "minute": int(session.minute[signal_index]),
            "motif": motif,
            "side": side,
            "variant": variant,
            "base_key": f"{motif}|{side}|{variant}",
            "limit_price": limit_price,
            "entry_timeout_bars": timeout,
            "close": float(session.close[signal_index]),
            "vwap_distance_pct": (float(session.close[signal_index]) - float(session.vwap[signal_index]))
            / max(float(session.close[signal_index]), 1e-9),
            "ema_diff_pct": (float(session.ema[9][signal_index]) - float(session.ema[21][signal_index]))
            / max(float(session.close[signal_index]), 1e-9),
            "volume_ratio": float(session.volume_ratio_20[signal_index]),
        }
    )


def build_base_specs(orders: pd.DataFrame, *, min_signals: int) -> list[dict[str, Any]]:
    if orders.empty:
        return []
    rows: list[dict[str, Any]] = []
    for base_key, group in orders.groupby("base_key", sort=True):
        motif, side, variant = str(base_key).split("|", 2)
        for window_name, start, end in TIME_WINDOWS:
            count = int(((group["minute"] >= start) & (group["minute"] < end)).sum())
            if count >= min_signals:
                rows.append(
                    {
                        "base_key": base_key,
                        "motif": motif,
                        "side": side,
                        "variant": variant,
                        "window_name": window_name,
                        "entry_start_minute": start,
                        "entry_cutoff_minute": end,
                        "signal_count": count,
                    }
                )
    return rows


def rank_base_specs(base_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        base_specs,
        key=lambda row: (
            row["motif"] == "snapback_limit",
            row["window_name"] != "all",
            row["signal_count"],
        ),
        reverse=True,
    )


def build_brackets(commission_side: float, *, min_static_payoff_ratio: float = 1.0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target, stop, hold in product(
        (0.18, 0.25, 0.32, 0.40, 0.45, 0.50, 0.55, 0.65, 0.80),
        (0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80),
        (2, 3, 5, 8, 13),
    ):
        static_payoff = (target - 2 * commission_side) / max(stop + 2 * commission_side, 1e-9)
        if static_payoff < min_static_payoff_ratio:
            continue
        rows.append(
            {
                "target_per_share": target,
                "stop_per_share": stop,
                "max_hold_minutes": hold,
                "static_net_payoff_ratio": static_payoff,
            }
        )
    return rows


def apply_base_spec(orders: pd.DataFrame, spec: dict[str, Any]) -> pd.DataFrame:
    return orders[
        (orders["base_key"] == spec["base_key"])
        & (orders["minute"] >= int(spec["entry_start_minute"]))
        & (orders["minute"] < int(spec["entry_cutoff_minute"]))
    ].sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def group_orders(orders: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in orders.to_dict("records"):
        grouped[str(row["session_date"])].append(row)
    for session_date in grouped:
        grouped[session_date].sort(key=lambda row: (int(row["signal_index"]), float(row["limit_price"])))
    return dict(grouped)


def backtest_limit_candidate(
    grouped: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    candidate: dict[str, Any],
) -> list[Trade]:
    trades: list[Trade] = []
    equity = float(candidate["initial_capital"])
    max_trades_per_day = int(candidate["max_trades_per_day"])
    daily_loss_limit = float(candidate["daily_loss_limit"])
    for session_date in sorted(grouped):
        session = sessions[session_date]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        for order in grouped[session_date]:
            if daily_count >= max_trades_per_day or daily_net <= -daily_loss_limit:
                break
            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                continue
            trade = simulate_limit_trade(session, order, candidate, equity, daily_net)
            if trade is None:
                continue
            trades.append(trade)
            equity = trade.equity_after
            daily_net += trade.net_pnl
            daily_count += 1
            last_exit = trade.exit_index
    return trades


def simulate_limit_trade(
    session: Any,
    order: dict[str, Any],
    candidate: dict[str, Any],
    equity_before: float,
    daily_net: float,
) -> Trade | None:
    side = str(order["side"])
    limit_price = float(order["limit_price"])
    signal_index = int(order["signal_index"])
    timeout = int(order["entry_timeout_bars"])
    fill_index: int | None = None
    for index in range(signal_index + 1, min(len(session), signal_index + timeout + 1)):
        if side == "long" and float(session.low[index]) <= limit_price:
            fill_index = index
            break
        if side == "short" and float(session.high[index]) >= limit_price:
            fill_index = index
            break
    if fill_index is None:
        return None
    commission_side = float(candidate["commission_per_share_side"])
    commission_per_share = 2 * commission_side
    stop_distance = float(candidate["stop_per_share"])
    remaining_daily_loss = max(0.0, float(candidate["daily_loss_limit"]) + daily_net)
    max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(limit_price + commission_side, 1e-9))
    shares = max(0, min(max_risk_shares, max_capital_shares))
    if shares <= 0:
        return None
    target_distance = float(candidate["target_per_share"])
    if side == "long":
        target = round_cent(limit_price + target_distance)
        stop = round_cent(limit_price - stop_distance)
    else:
        target = round_cent(limit_price - target_distance)
        stop = round_cent(limit_price + stop_distance)
    max_exit_index = min(len(session) - 1, fill_index + int(candidate["max_hold_minutes"]))
    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"
    for index in range(fill_index, max_exit_index + 1):
        if side == "long":
            stop_hit = float(session.low[index]) <= stop
            target_hit = float(session.high[index]) >= target
        else:
            stop_hit = float(session.high[index]) >= stop
            target_hit = float(session.low[index]) <= target
        if stop_hit and target_hit:
            exit_index = index
            exit_price = stop
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = stop
            outcome = "stop"
            break
        if target_hit:
            exit_index = index
            exit_price = target
            outcome = "target"
            break
    gross_per_share = exit_price - limit_price if side == "long" else limit_price - exit_price
    net_per_share = gross_per_share - commission_per_share
    net_pnl = net_per_share * shares
    equity_after = equity_before + net_pnl
    strategy_key = strategy_key_for(candidate)
    return Trade(
        strategy_key=strategy_key,
        session_date=str(order["session_date"]),
        motif=str(order["motif"]),
        side=side,
        entry_index=fill_index,
        exit_index=exit_index,
        entry_time=session.timestamp[fill_index],
        exit_time=session.timestamp[exit_index],
        entry=round(limit_price, 6),
        exit=round(exit_price, 6),
        stop=round(stop, 6),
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
    )


def candidate_row(
    candidate: dict[str, Any],
    trades: list[Trade],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
    recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
    formal_pass = (
        all_metrics["trades"] > args.min_all_trades
        and validation_metrics["trades"] >= args.min_validation_trades
        and all_metrics["win_rate"] > args.target_win_rate
        and validation_metrics["win_rate"] > args.target_win_rate
        and all_metrics["payoff_ratio"] > args.target_payoff_ratio
        and validation_metrics["payoff_ratio"] > args.target_payoff_ratio
        and all_metrics["worst_day"] >= -args.daily_loss_limit - 1e-6
        and validation_metrics["worst_day"] >= -args.daily_loss_limit - 1e-6
        and all_metrics["total_net_pnl"] > 0
        and validation_metrics["total_net_pnl"] > 0
    )
    row = {
        "strategy_key": strategy_key_for(candidate),
        "formal_pass": formal_pass,
        "base_key": candidate["base_key"],
        "motif": candidate["motif"],
        "side": candidate["side"],
        "variant": candidate["variant"],
        "window_name": candidate["window_name"],
        "entry_start_minute": candidate["entry_start_minute"],
        "entry_cutoff_minute": candidate["entry_cutoff_minute"],
        "signal_count": candidate["signal_count"],
        "target_per_share": candidate["target_per_share"],
        "stop_per_share": candidate["stop_per_share"],
        "max_hold_minutes": candidate["max_hold_minutes"],
        "static_net_payoff_ratio": candidate["static_net_payoff_ratio"],
        "initial_capital": candidate["initial_capital"],
        "daily_loss_limit": candidate["daily_loss_limit"],
        "commission_per_share_side": candidate["commission_per_share_side"],
        "max_trades_per_day": candidate["max_trades_per_day"],
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    return row


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    goal_shape = (
        row["all_trades"] > 200
        and row["all_win_rate"] > 0.60
        and row["all_payoff_ratio"] > 1.0
        and row["all_worst_day"] >= -500.0
    )
    return (
        bool(row["formal_pass"]),
        goal_shape,
        row["all_win_rate"],
        row["all_payoff_ratio"],
        row["all_total_net_pnl"],
        row["validation_win_rate"],
        row["validation_payoff_ratio"],
        row["validation_total_net_pnl"],
        row["all_trades"],
    )


def strategy_key_for(candidate: dict[str, Any]) -> str:
    return (
        f"{candidate['motif']}|{candidate['side']}|{candidate['variant']}|{candidate['window_name']}|"
        f"t={float(candidate['target_per_share']):.2f}|s={float(candidate['stop_per_share']):.2f}|"
        f"h={int(candidate['max_hold_minutes'])}"
    )


def base_spec_from_row(row: dict[str, Any]) -> dict[str, Any]:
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


def write_report(path: Path, summary: dict[str, Any], trades: list[Trade]) -> None:
    lines = [
        "# TQQQ Limit-Entry Scalp Research",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- orders: {summary['orders']}; candidates: {summary['tested_candidates']}",
        f"- formal passes: {summary['formal_passes']}; goal shape passes: {summary['goal_shape_passes']}",
        "",
        "## Top Candidates",
        "",
    ]
    top = summary["top_candidates"][:10]
    if top:
        lines.append("| rank | pass | strategy | trades | win | payoff | net | worst day | valid trades | valid win | valid payoff | valid net |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for idx, row in enumerate(top, start=1):
            lines.append(
                f"| {idx} | {row['formal_pass']} | `{row['strategy_key']}` | {row['all_trades']} | "
                f"{row['all_win_rate']:.1%} | {row['all_payoff_ratio']:.2f} | "
                f"${row['all_total_net_pnl']:,.2f} | ${row['all_worst_day']:,.2f} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"{row['validation_payoff_ratio']:.2f} | ${row['validation_total_net_pnl']:,.2f} |"
            )
    if trades:
        metrics = summarize(trades)
        lines += [
            "",
            "## Current Top Path",
            "",
            f"- trades: {metrics['trades']}, win: {metrics['win_rate']:.1%}, payoff: {metrics['payoff_ratio']:.2f}",
            f"- total net: ${metrics['total_net_pnl']:.2f}, worst day: ${metrics['worst_day']:.2f}",
            f"- ending equity: ${metrics['ending_equity']:.2f}, return: {metrics['return_pct']:.2%}",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cents_label(value: float) -> str:
    return f"{int(round(value * 100)):02d}c"


def parse_csv_arg(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


if __name__ == "__main__":
    raise SystemExit(main())
