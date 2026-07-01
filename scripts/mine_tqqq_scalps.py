from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from itertools import combinations, product
from pathlib import Path
from typing import Any, Callable

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.strategy_research import (  # noqa: E402
    ENTRY_CUTOFF_MINUTE,
    RTH_START_MINUTE,
    load_rth_sessions,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_polygon_730d_capital20k_scalps"

FilterFn = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class Trade:
    strategy_key: str
    session_date: str
    motif: str
    side: str
    entry_index: int
    exit_index: int
    entry_time: str
    exit_time: str
    entry: float
    exit: float
    stop: float
    target: float
    gross_per_share: float
    commission_per_share: float
    net_per_share: float
    shares: int
    notional: float
    equity_before: float
    equity_after: float
    net_pnl: float
    outcome: str
    hold_minutes: int


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine first-pass TQQQ 1m intraday scalp candidates.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--min-signals", type=int, default=120)
    parser.add_argument("--min-all-trades", type=int, default=200)
    parser.add_argument("--min-validation-trades", type=int, default=60)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-payoff-ratio", type=float, default=1.0)
    parser.add_argument("--entry-cutoff-minute", type=int, default=RTH_START_MINUTE + 180)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--max-filter-depth", type=int, default=1)
    parser.add_argument("--limit-base-groups", type=int, default=0)
    parser.add_argument("--base-offset", type=int, default=0)
    parser.add_argument("--limit-filters", type=int, default=0)
    parser.add_argument("--limit-brackets", type=int, default=0)
    parser.add_argument("--include-motifs", default="")
    parser.add_argument("--include-sides", default="")
    parser.add_argument("--include-bar-probe", action="store_true")
    parser.add_argument("--min-static-net-payoff-ratio", type=float, default=0.0)
    args = parser.parse_args(argv)

    if args.initial_capital <= 0:
        raise ValueError("initial-capital must be positive")
    if args.daily_loss_limit <= 0:
        raise ValueError("daily-loss-limit must be positive")
    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    signals_path = args.out_dir / "tqqq_scalp_signals.csv"
    signals = build_signals(
        sessions,
        entry_cutoff_minute=args.entry_cutoff_minute,
        include_bar_probe=args.include_bar_probe,
    )
    signals.to_csv(signals_path, index=False)

    base_groups = build_base_groups(signals, min_signals=args.min_signals)
    base_groups = filter_base_groups(base_groups, motifs=parse_csv_arg(args.include_motifs), sides=parse_csv_arg(args.include_sides))
    if args.base_offset > 0:
        base_groups = base_groups[args.base_offset :]
    if args.limit_base_groups > 0:
        base_groups = base_groups[: args.limit_base_groups]
    filter_sets = build_filter_sets(build_atomic_filters(), max_depth=args.max_filter_depth)
    if args.limit_filters > 0:
        filter_sets = filter_sets[: args.limit_filters]
    bracket_params = build_bracket_params()
    if args.min_static_net_payoff_ratio > 0:
        bracket_params = [
            bracket
            for bracket in bracket_params
            if static_net_payoff_ratio(bracket, args.commission_per_share_side) > args.min_static_net_payoff_ratio
        ]
    if args.limit_brackets > 0:
        bracket_params = bracket_params[: args.limit_brackets]

    rows: list[dict[str, Any]] = []
    best_trades: list[Trade] = []
    best_key: tuple[Any, ...] | None = None
    total = max(1, len(base_groups) * len(filter_sets) * len(bracket_params))
    evaluated = 0
    skipped_thin = 0
    for base_index, base in enumerate(base_groups, start=1):
        base_frame = select_base_group(signals, base)
        for filter_index, filter_set in enumerate(filter_sets, start=1):
            selected = apply_filter_set(base_frame, filter_set)
            if len(selected) < args.min_signals:
                skipped_thin += len(bracket_params)
                continue
            grouped = group_signals(selected)
            filter_name = filter_set_name(filter_set)
            for bracket in bracket_params:
                evaluated += 1
                if evaluated == 1 or evaluated % 5000 == 0:
                    print(
                        f"TQQQ scalp {evaluated}/{total} "
                        f"base {base_index}/{len(base_groups)} filter {filter_index}/{len(filter_sets)} "
                        f"signals={len(selected)}",
                        flush=True,
                    )
                candidate = {
                    **base,
                    **bracket,
                    "filter_spec": filter_name,
                    "initial_capital": args.initial_capital,
                    "commission_per_share_side": args.commission_per_share_side,
                    "round_trip_commission_per_share": 2 * args.commission_per_share_side,
                    "daily_loss_limit": args.daily_loss_limit,
                    "max_trades_per_day": args.max_trades_per_day,
                }
                strategy_key = strategy_key_for(candidate)
                trades = backtest_candidate(
                    grouped,
                    sessions,
                    candidate,
                    strategy_key=strategy_key,
                )
                row = candidate_row(candidate, trades, split_date, recent_start, args)
                rows.append(row)
                sort_key = candidate_sort_key(row)
                if best_key is None or sort_key > best_key:
                    best_key = sort_key
                    best_trades = trades

    rows.sort(key=candidate_sort_key, reverse=True)
    candidates_path = args.out_dir / "tqqq_scalp_candidates.csv"
    write_rows(candidates_path, rows)

    top_trades_path = args.out_dir / "tqqq_scalp_top_trades.csv"
    if rows:
        top = rows[0]
        top_base = {
            "motif": top["motif"],
            "side": top["side"],
            "variant": top["variant"],
        }
        top_selected = apply_filter_set(select_base_group(signals, top_base), parse_filter_set(top["filter_spec"]))
        top_trades = backtest_candidate(
            group_signals(top_selected),
            sessions,
            top,
            strategy_key=top["strategy_key"],
        )
        write_trades(top_trades_path, top_trades)
        best_trades = top_trades
    elif best_trades:
        write_trades(top_trades_path, best_trades)

    report_path = args.out_dir / "tqqq_scalp_report.md"
    summary = {
        "data": str(args.data),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "signals": len(signals),
        "base_groups": len(base_groups),
        "filter_sets": len(filter_sets),
        "bracket_params": len(bracket_params),
        "tested_candidates": len(rows),
        "skipped_thin_candidates": skipped_thin,
        "target_win_rate": args.target_win_rate,
        "target_payoff_ratio": args.target_payoff_ratio,
        "formal_passes": sum(1 for row in rows if row["formal_pass"]),
        "goal_shape_passes": sum(
            1
            for row in rows
            if row["all_trades"] > args.min_all_trades
            and row["all_win_rate"] > args.target_win_rate
            and row["all_payoff_ratio"] > args.target_payoff_ratio
            and row["all_worst_day"] >= -args.daily_loss_limit - 1e-6
        ),
        "positive_avg_passes": sum(1 for row in rows if row["all_avg_net_per_share"] > 0),
        "positive_return_passes": sum(1 for row in rows if row["all_return_pct"] > 0),
        "assumptions": {
            "instrument": "TQQQ",
            "pnl_unit": "dollars_per_share_and_total_dollars",
            "position_sizing": "full notional integer shares from current equity",
            "initial_capital": args.initial_capital,
            "commission_per_share_side": args.commission_per_share_side,
            "round_trip_commission_per_share": 2 * args.commission_per_share_side,
            "slippage_per_share_side": 0.0,
            "daily_loss_limit": args.daily_loss_limit,
            "ambiguous_same_bar_fill": "stop_first",
            "overlap": "one open trade at a time per session",
            "max_trades_per_day": args.max_trades_per_day,
            "formal_pass": (
                f"trades > {args.min_all_trades}, win > {args.target_win_rate:.0%}, "
                f"payoff > {args.target_payoff_ratio:.2f}, worst day >= -${args.daily_loss_limit:.2f}"
            ),
        },
        "top_candidates": rows[:20],
        "output_files": {
            "signals": str(signals_path),
            "candidates": str(candidates_path),
            "top_trades": str(top_trades_path),
            "report": str(report_path),
        },
    }
    summary_path = args.out_dir / "tqqq_scalp_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, rows, best_trades)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_signals(
    sessions: dict[str, Any],
    *,
    entry_cutoff_minute: int,
    include_bar_probe: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    context = prior_context(sessions)
    for session_date, session in sessions.items():
        for signal_index in range(2, len(session) - 1):
            minute = int(session.minute[signal_index])
            if minute < RTH_START_MINUTE + 5 or minute >= entry_cutoff_minute:
                continue
            base = signal_features(session, session_date, signal_index, context.get(session_date, {}))
            add_opening_seed_signals(rows, seen, base, session, signal_index)
            add_vwap_cross_signals(rows, seen, base, session, signal_index)
            add_failed_extreme_signals(rows, seen, base, session, signal_index)
            add_micro_momentum_signals(rows, seen, base, session, signal_index)
            add_micro_reversal_signals(rows, seen, base, session, signal_index)
            add_ema_reclaim_signals(rows, seen, base, session, signal_index)
            add_range_break_signals(rows, seen, base, session, signal_index)
            if include_bar_probe:
                add_bar_probe_signals(rows, seen, base)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["session_date", "entry_index", "motif", "variant"]).reset_index(drop=True)


def prior_context(sessions: dict[str, Any]) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    previous: Any | None = None
    for session_date in sorted(sessions):
        session = sessions[session_date]
        if previous is None:
            rows[session_date] = {
                "prior_close": math.nan,
                "prior_high": math.nan,
                "prior_low": math.nan,
                "prior_range_pct": math.nan,
                "gap_pct": math.nan,
            }
        else:
            prior_close = float(previous.close[-1])
            rows[session_date] = {
                "prior_close": prior_close,
                "prior_high": float(max(previous.high)),
                "prior_low": float(min(previous.low)),
                "prior_range_pct": (float(max(previous.high)) - float(min(previous.low))) / prior_close,
                "gap_pct": (float(session.open[0]) - prior_close) / prior_close,
            }
        previous = session
    return rows


def signal_features(
    session: Any,
    session_date: str,
    signal_index: int,
    context: dict[str, float],
) -> dict[str, Any]:
    entry_index = signal_index + 1
    high = float(session.high[signal_index])
    low = float(session.low[signal_index])
    open_ = float(session.open[signal_index])
    close = float(session.close[signal_index])
    signal_range = max(0.0, high - low)
    close_pos = 0.5 if signal_range == 0.0 else (close - low) / signal_range
    price = max(close, 1e-9)
    return {
        "session_date": session_date,
        "signal_time": session.timestamp[signal_index],
        "entry_time": session.timestamp[entry_index],
        "signal_index": signal_index,
        "entry_index": entry_index,
        "minute": int(session.minute[signal_index]),
        "entry": float(session.open[entry_index]),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "signal_range": signal_range,
        "signal_range_pct": signal_range / price,
        "close_pos": close_pos,
        "bar_move_pct": (close - open_) / max(open_, 1e-9),
        "body": abs(close - open_),
        "upper_wick": max(0.0, high - max(open_, close)),
        "lower_wick": max(0.0, min(open_, close) - low),
        "volume_ratio": value_at(session.volume_ratio_20, signal_index),
        "vwap_distance_pct": (close - value_at(session.vwap, signal_index)) / price,
        "ema_diff_pct": (value_at(session.ema[9], signal_index) - value_at(session.ema[21], signal_index)) / price,
        "session_move_pct": (close - float(session.open[0])) / max(float(session.open[0]), 1e-9),
        "prev_3_move_pct": previous_move_pct(session, signal_index, 3),
        "prev_5_move_pct": previous_move_pct(session, signal_index, 5),
        "prev_10_move_pct": previous_move_pct(session, signal_index, 10),
        "prev_30_move_pct": previous_move_pct(session, signal_index, 30),
        **context,
    }


def add_opening_seed_signals(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    session: Any,
    signal_index: int,
) -> None:
    for seed_minutes in (5, 10, 15, 20, 30):
        if signal_index <= seed_minutes or len(session) <= seed_minutes + 1:
            continue
        seed = opening_seed(session, seed_minutes)
        close = float(session.close[signal_index])
        previous_close = float(session.close[signal_index - 1])
        high = float(session.high[signal_index])
        low = float(session.low[signal_index])
        open_ = float(session.open[signal_index])
        close_pos = base["close_pos"]
        upper_wick = base["upper_wick"]
        lower_wick = base["lower_wick"]
        for drive_bps, buffer in product((20, 35, 50, 75, 100, 150), (0.0, 0.03, 0.06, 0.10)):
            drive = drive_bps / 10000.0
            seed_fields = {
                "seed_minutes": seed_minutes,
                "seed_move_pct": seed["move_pct"],
                "seed_range_pct": seed["range_pct"],
                "seed_high": seed["high"],
                "seed_low": seed["low"],
            }
            if (
                seed["move_pct"] >= drive
                and previous_close <= seed["high"]
                and close > seed["high"] + buffer
                and close >= open_
                and close_pos >= 0.60
            ):
                add_signal(
                    rows,
                    seen,
                    base,
                    seed_fields,
                    "opening_seed_breakout",
                    "long",
                    f"seed{seed_minutes}_drive{drive_bps}bp_buf{cents_label(buffer)}",
                )
            if (
                seed["move_pct"] <= -drive
                and previous_close >= seed["low"]
                and close < seed["low"] - buffer
                and close <= open_
                and close_pos <= 0.40
            ):
                add_signal(
                    rows,
                    seen,
                    base,
                    seed_fields,
                    "opening_seed_breakout",
                    "short",
                    f"seed{seed_minutes}_drive{drive_bps}bp_buf{cents_label(buffer)}",
                )
            if (
                seed["move_pct"] >= drive
                and high >= seed["high"] + buffer
                and close < seed["high"]
                and close <= open_
                and close_pos <= 0.40
                and upper_wick >= max(0.03, buffer)
            ):
                add_signal(
                    rows,
                    seen,
                    base,
                    seed_fields,
                    "opening_failed_impulse",
                    "short",
                    f"seed{seed_minutes}_drive{drive_bps}bp_buf{cents_label(buffer)}",
                )
            if (
                seed["move_pct"] <= -drive
                and low <= seed["low"] - buffer
                and close > seed["low"]
                and close >= open_
                and close_pos >= 0.60
                and lower_wick >= max(0.03, buffer)
            ):
                add_signal(
                    rows,
                    seen,
                    base,
                    seed_fields,
                    "opening_failed_impulse",
                    "long",
                    f"seed{seed_minutes}_drive{drive_bps}bp_buf{cents_label(buffer)}",
                )


def add_vwap_cross_signals(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    session: Any,
    signal_index: int,
) -> None:
    previous_close = float(session.close[signal_index - 1])
    previous_vwap = value_at(session.vwap, signal_index - 1)
    close = float(session.close[signal_index])
    vwap = value_at(session.vwap, signal_index)
    for buffer in (0.0, 0.03, 0.06, 0.10):
        extra = {"seed_minutes": 0, "seed_move_pct": math.nan, "seed_range_pct": math.nan}
        if (
            previous_close <= previous_vwap - buffer
            and close > vwap + buffer
            and base["close_pos"] >= 0.65
            and base["prev_3_move_pct"] > 0
        ):
            add_signal(
                rows,
                seen,
                base,
                extra,
                "vwap_reclaim",
                "long",
                f"buf{cents_label(buffer)}",
            )
        if (
            previous_close >= previous_vwap + buffer
            and close < vwap - buffer
            and base["close_pos"] <= 0.35
            and base["prev_3_move_pct"] < 0
        ):
            add_signal(
                rows,
                seen,
                base,
                extra,
                "vwap_reject",
                "short",
                f"buf{cents_label(buffer)}",
            )


def add_failed_extreme_signals(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    session: Any,
    signal_index: int,
) -> None:
    high = float(session.high[signal_index])
    low = float(session.low[signal_index])
    close = float(session.close[signal_index])
    extra = {"seed_minutes": 0, "seed_move_pct": math.nan, "seed_range_pct": math.nan}
    for lookback, buffer, wick_min in product((10, 20, 30, 60), (0.0, 0.03, 0.06), (0.03, 0.06, 0.10)):
        if signal_index < lookback:
            continue
        prior_high = float(max(session.high[signal_index - lookback : signal_index]))
        prior_low = float(min(session.low[signal_index - lookback : signal_index]))
        if (
            high >= prior_high + buffer
            and close < prior_high
            and base["close_pos"] <= 0.35
            and base["upper_wick"] >= wick_min
        ):
            add_signal(
                rows,
                seen,
                base,
                extra,
                "failed_intraday_extreme",
                "short",
                f"lb{lookback}_buf{cents_label(buffer)}_wick{cents_label(wick_min)}",
            )
        if (
            low <= prior_low - buffer
            and close > prior_low
            and base["close_pos"] >= 0.65
            and base["lower_wick"] >= wick_min
        ):
            add_signal(
                rows,
                seen,
                base,
                extra,
                "failed_intraday_extreme",
                "long",
                f"lb{lookback}_buf{cents_label(buffer)}_wick{cents_label(wick_min)}",
            )


def add_micro_momentum_signals(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    session: Any,
    signal_index: int,
) -> None:
    close = float(session.close[signal_index])
    open_ = float(session.open[signal_index])
    vwap = value_at(session.vwap, signal_index)
    ema9 = value_at(session.ema[9], signal_index)
    ema21 = value_at(session.ema[21], signal_index)
    extra = {"seed_minutes": 0, "seed_move_pct": math.nan, "seed_range_pct": math.nan}
    for lookback, move_bps in product((3, 5, 10), (8, 12, 18, 25, 35, 50)):
        if signal_index < lookback:
            continue
        move = previous_move_pct(session, signal_index, lookback)
        threshold = move_bps / 10000.0
        if (
            move >= threshold
            and close >= open_
            and base["close_pos"] >= 0.60
            and close >= min(vwap, ema9)
            and ema9 >= ema21
        ):
            add_signal(
                rows,
                seen,
                base,
                extra,
                "micro_momentum",
                "long",
                f"lb{lookback}_move{move_bps}bp",
            )
        if (
            move <= -threshold
            and close <= open_
            and base["close_pos"] <= 0.40
            and close <= max(vwap, ema9)
            and ema9 <= ema21
        ):
            add_signal(
                rows,
                seen,
                base,
                extra,
                "micro_momentum",
                "short",
                f"lb{lookback}_move{move_bps}bp",
            )


def add_micro_reversal_signals(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    session: Any,
    signal_index: int,
) -> None:
    close = float(session.close[signal_index])
    open_ = float(session.open[signal_index])
    extra = {"seed_minutes": 0, "seed_move_pct": math.nan, "seed_range_pct": math.nan}
    for lookback, move_bps, wick_min in product((3, 5, 10), (15, 25, 35, 50, 75), (0.03, 0.06, 0.10)):
        if signal_index < lookback:
            continue
        move = previous_move_pct(session, signal_index, lookback)
        threshold = move_bps / 10000.0
        if (
            move <= -threshold
            and close >= open_
            and base["close_pos"] >= 0.65
            and base["lower_wick"] >= wick_min
        ):
            add_signal(
                rows,
                seen,
                base,
                extra,
                "micro_reversal",
                "long",
                f"lb{lookback}_move{move_bps}bp_wick{cents_label(wick_min)}",
            )
        if (
            move >= threshold
            and close <= open_
            and base["close_pos"] <= 0.35
            and base["upper_wick"] >= wick_min
        ):
            add_signal(
                rows,
                seen,
                base,
                extra,
                "micro_reversal",
                "short",
                f"lb{lookback}_move{move_bps}bp_wick{cents_label(wick_min)}",
            )


def add_ema_reclaim_signals(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    session: Any,
    signal_index: int,
) -> None:
    previous_close = float(session.close[signal_index - 1])
    close = float(session.close[signal_index])
    ema9 = value_at(session.ema[9], signal_index)
    ema21 = value_at(session.ema[21], signal_index)
    previous_ema9 = value_at(session.ema[9], signal_index - 1)
    extra = {"seed_minutes": 0, "seed_move_pct": math.nan, "seed_range_pct": math.nan}
    for buffer in (0.0, 0.03, 0.06, 0.10):
        if (
            ema9 >= ema21
            and previous_close <= previous_ema9 - buffer
            and close > ema9 + buffer
            and base["close_pos"] >= 0.60
        ):
            add_signal(
                rows,
                seen,
                base,
                extra,
                "ema_reclaim",
                "long",
                f"buf{cents_label(buffer)}",
            )
        if (
            ema9 <= ema21
            and previous_close >= previous_ema9 + buffer
            and close < ema9 - buffer
            and base["close_pos"] <= 0.40
        ):
            add_signal(
                rows,
                seen,
                base,
                extra,
                "ema_reclaim",
                "short",
                f"buf{cents_label(buffer)}",
            )


def add_range_break_signals(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    session: Any,
    signal_index: int,
) -> None:
    close = float(session.close[signal_index])
    previous_close = float(session.close[signal_index - 1])
    high = float(session.high[signal_index])
    low = float(session.low[signal_index])
    extra = {"seed_minutes": 0, "seed_move_pct": math.nan, "seed_range_pct": math.nan}
    for lookback, buffer in product((5, 10, 20, 30), (0.0, 0.03, 0.06, 0.10)):
        if signal_index < lookback:
            continue
        prior_high = float(max(session.high[signal_index - lookback : signal_index]))
        prior_low = float(min(session.low[signal_index - lookback : signal_index]))
        if previous_close <= prior_high and close > prior_high + buffer and base["close_pos"] >= 0.65:
            add_signal(
                rows,
                seen,
                base,
                extra,
                "range_breakout",
                "long",
                f"lb{lookback}_buf{cents_label(buffer)}",
            )
        if previous_close >= prior_low and close < prior_low - buffer and base["close_pos"] <= 0.35:
            add_signal(
                rows,
                seen,
                base,
                extra,
                "range_breakout",
                "short",
                f"lb{lookback}_buf{cents_label(buffer)}",
            )
        if high >= prior_high + buffer and close < prior_high and base["close_pos"] <= 0.35:
            add_signal(
                rows,
                seen,
                base,
                extra,
                "range_break_fail",
                "short",
                f"lb{lookback}_buf{cents_label(buffer)}",
            )
        if low <= prior_low - buffer and close > prior_low and base["close_pos"] >= 0.65:
            add_signal(
                rows,
                seen,
                base,
                extra,
                "range_break_fail",
                "long",
                f"lb{lookback}_buf{cents_label(buffer)}",
            )


def opening_seed(session: Any, seed_minutes: int) -> dict[str, float]:
    seed_open = float(session.open[0])
    seed_close = float(session.close[seed_minutes - 1])
    seed_high = float(max(session.high[:seed_minutes]))
    seed_low = float(min(session.low[:seed_minutes]))
    return {
        "high": seed_high,
        "low": seed_low,
        "move_pct": (seed_close - seed_open) / max(seed_open, 1e-9),
        "range_pct": (seed_high - seed_low) / max(seed_open, 1e-9),
    }


def add_signal(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    extra: dict[str, Any],
    motif: str,
    side: str,
    variant: str,
) -> None:
    key = (base["session_date"], base["entry_index"], motif, side, variant)
    if key in seen:
        return
    seen.add(key)
    rows.append({**base, **extra, "motif": motif, "side": side, "variant": variant})


def add_bar_probe_signals(rows: list[dict[str, Any]], seen: set[tuple[Any, ...]], base: dict[str, Any]) -> None:
    extra = {"seed_minutes": 0, "seed_move_pct": math.nan, "seed_range_pct": math.nan}
    add_signal(rows, seen, base, extra, "bar_probe", "long", "all")
    add_signal(rows, seen, base, extra, "bar_probe", "short", "all")


def build_base_groups(signals: pd.DataFrame, *, min_signals: int) -> list[dict[str, Any]]:
    if signals.empty:
        return []
    grouped = (
        signals.groupby(["motif", "side", "variant"], sort=False)
        .size()
        .reset_index(name="signal_count")
        .sort_values(["signal_count", "motif", "side", "variant"], ascending=[False, True, True, True])
    )
    grouped = grouped[grouped["signal_count"] >= min_signals]
    return grouped.to_dict("records")


def parse_csv_arg(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def filter_base_groups(
    base_groups: list[dict[str, Any]],
    *,
    motifs: set[str],
    sides: set[str],
) -> list[dict[str, Any]]:
    rows = base_groups
    if motifs:
        rows = [row for row in rows if str(row["motif"]) in motifs]
    if sides:
        rows = [row for row in rows if str(row["side"]) in sides]
    return rows


def select_base_group(signals: pd.DataFrame, base: dict[str, Any]) -> pd.DataFrame:
    return signals[
        (signals["motif"] == base["motif"])
        & (signals["side"] == base["side"])
        & (signals["variant"] == base["variant"])
    ].sort_values(["session_date", "entry_index"]).reset_index(drop=True)


def build_atomic_filters() -> list[dict[str, Any]]:
    return [
        spec("first30", "time", lambda f: f["minute"].between(RTH_START_MINUTE + 5, RTH_START_MINUTE + 29)),
        spec("first60", "time", lambda f: f["minute"].between(RTH_START_MINUTE + 5, RTH_START_MINUTE + 59)),
        spec("after_first30", "time", lambda f: f["minute"].between(RTH_START_MINUTE + 30, RTH_START_MINUTE + 179)),
        spec("vwap_align", "vwap", side_aligned("vwap_distance_pct", 0.0, "momentum")),
        spec("vwap_against", "vwap", side_aligned("vwap_distance_pct", 0.0, "reversal")),
        spec("ema_align", "ema", side_aligned("ema_diff_pct", 0.0, "momentum")),
        spec("ema_against", "ema", side_aligned("ema_diff_pct", 0.0, "reversal")),
        spec("strong_close", "close_pos", strong_close),
        spec("weak_close", "close_pos", weak_close),
        spec("vol120", "volume", lambda f: f["volume_ratio"] >= 1.20),
        spec("vol_calm100", "volume", lambda f: f["volume_ratio"] <= 1.00),
        spec("session_momo30bp", "session_move", side_aligned("session_move_pct", 0.003, "momentum")),
        spec("session_revert30bp", "session_move", side_aligned("session_move_pct", 0.003, "reversal")),
        spec("prev5_momo08bp", "prev5", side_aligned("prev_5_move_pct", 0.0008, "momentum")),
        spec("prev5_revert08bp", "prev5", side_aligned("prev_5_move_pct", 0.0008, "reversal")),
        spec("prev10_momo10bp", "prev10", side_aligned("prev_10_move_pct", 0.001, "momentum")),
        spec("prev10_revert10bp", "prev10", side_aligned("prev_10_move_pct", 0.001, "reversal")),
        spec("seed_range30bp", "seed_range", lambda f: f["seed_range_pct"].fillna(0.0) >= 0.003),
        spec("seed_range60bp", "seed_range", lambda f: f["seed_range_pct"].fillna(0.0) >= 0.006),
        spec("gap_momo30bp", "gap", side_aligned("gap_pct", 0.003, "momentum")),
        spec("gap_revert30bp", "gap", side_aligned("gap_pct", 0.003, "reversal")),
    ]


def spec(name: str, category: str, fn: FilterFn) -> dict[str, Any]:
    return {"name": name, "category": category, "fn": fn}


def build_filter_sets(filters: list[dict[str, Any]], *, max_depth: int) -> list[tuple[dict[str, Any], ...]]:
    filter_sets: list[tuple[dict[str, Any], ...]] = [()]
    for depth in range(1, max_depth + 1):
        for combo in combinations(filters, depth):
            categories = [item["category"] for item in combo]
            if len(categories) == len(set(categories)):
                filter_sets.append(combo)
    return filter_sets


def apply_filter_set(frame: pd.DataFrame, filter_set: tuple[dict[str, Any], ...]) -> pd.DataFrame:
    if frame.empty or not filter_set:
        return frame
    mask = pd.Series(True, index=frame.index)
    for item in filter_set:
        mask &= item["fn"](frame).fillna(False)
    return frame[mask].sort_values(["session_date", "entry_index"]).reset_index(drop=True)


def filter_set_name(filter_set: tuple[dict[str, Any], ...]) -> str:
    if not filter_set:
        return "all"
    return "&".join(item["name"] for item in filter_set)


def parse_filter_set(raw: str) -> tuple[dict[str, Any], ...]:
    if raw == "all":
        return ()
    by_name = {item["name"]: item for item in build_atomic_filters()}
    return tuple(by_name[name] for name in raw.split("&") if name)


def side_aligned(column: str, threshold: float, mode: str) -> FilterFn:
    def predicate(frame: pd.DataFrame) -> pd.Series:
        value = frame[column].fillna(0.0)
        if mode == "momentum":
            return ((frame["side"] == "long") & (value >= threshold)) | (
                (frame["side"] == "short") & (value <= -threshold)
            )
        return ((frame["side"] == "long") & (value <= -threshold)) | (
            (frame["side"] == "short") & (value >= threshold)
        )

    return predicate


def strong_close(frame: pd.DataFrame) -> pd.Series:
    return ((frame["side"] == "long") & (frame["close_pos"] >= 0.70)) | (
        (frame["side"] == "short") & (frame["close_pos"] <= 0.30)
    )


def weak_close(frame: pd.DataFrame) -> pd.Series:
    return ((frame["side"] == "long") & (frame["close_pos"] <= 0.35)) | (
        (frame["side"] == "short") & (frame["close_pos"] >= 0.65)
    )


def build_bracket_params() -> list[dict[str, float | int]]:
    targets = (0.18, 0.25, 0.32, 0.40, 0.50, 0.65, 0.80)
    stops = (0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30)
    holds = (1, 2, 3, 5, 8, 13)
    rows = []
    for target, stop, hold in product(targets, stops, holds):
        rows.append(
            {
                "target_per_share": target,
                "stop_per_share": stop,
                "max_hold_minutes": hold,
            }
        )
    return rows


def static_net_payoff_ratio(bracket: dict[str, float | int], commission_per_share_side: float) -> float:
    target_net = float(bracket["target_per_share"]) - 2 * commission_per_share_side
    stop_net = float(bracket["stop_per_share"]) + 2 * commission_per_share_side
    if stop_net <= 0:
        return 0.0
    return target_net / stop_net


def group_signals(signals: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in signals.to_dict("records"):
        grouped[str(row["session_date"])].append(row)
    for session_date in grouped:
        grouped[session_date].sort(key=lambda row: (int(row["entry_index"]), str(row["motif"]), str(row["variant"])))
    return dict(grouped)


def backtest_candidate(
    grouped: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    candidate: dict[str, Any],
    *,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    max_trades_per_day = int(candidate["max_trades_per_day"])
    daily_loss_limit = float(candidate["daily_loss_limit"])
    equity = float(candidate["initial_capital"])
    for session_date in sorted(grouped):
        session = sessions[session_date]
        last_exit_index = -1
        daily_count = 0
        daily_net = 0.0
        for signal in grouped[session_date]:
            entry_index = int(signal["entry_index"])
            if entry_index <= last_exit_index:
                continue
            if daily_net <= -daily_loss_limit:
                break
            if daily_count >= max_trades_per_day:
                break
            trade = simulate_trade(
                session,
                session_date,
                signal,
                candidate,
                strategy_key,
                equity_before=equity,
                daily_net=daily_net,
            )
            if trade is None:
                continue
            trades.append(trade)
            equity = trade.equity_after
            daily_net += trade.net_pnl
            last_exit_index = trade.exit_index
            daily_count += 1
    return trades


def simulate_trade(
    session: Any,
    session_date: str,
    signal: dict[str, Any],
    candidate: dict[str, Any],
    strategy_key: str,
    *,
    equity_before: float,
    daily_net: float,
) -> Trade | None:
    entry_index = int(signal["entry_index"])
    if entry_index >= len(session):
        return None
    side = str(signal["side"])
    entry = float(session.open[entry_index])
    commission_side = float(candidate["commission_per_share_side"])
    commission_per_share = 2 * commission_side
    daily_loss_limit = float(candidate["daily_loss_limit"])
    target_distance = float(candidate["target_per_share"])
    stop_distance = float(candidate["stop_per_share"])
    remaining_daily_loss = max(0.0, daily_loss_limit + daily_net)
    max_stop_loss_per_share = stop_distance + commission_per_share
    max_risk_shares = math.floor(remaining_daily_loss / max(max_stop_loss_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(entry + commission_side, 1e-9))
    shares = max(0, min(max_capital_shares, max_risk_shares))
    if shares <= 0:
        return None
    if side == "long":
        target = round_cent(entry + target_distance)
        stop = round_cent(entry - stop_distance)
    else:
        target = round_cent(entry - target_distance)
        stop = round_cent(entry + stop_distance)
    max_exit_index = min(len(session) - 1, entry_index + int(candidate["max_hold_minutes"]))
    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"
    for index in range(entry_index, max_exit_index + 1):
        open_price = float(session.open[index])
        if index > entry_index:
            if side == "long" and open_price <= stop:
                exit_index = index
                exit_price = open_price
                outcome = "stop_gap_open"
                break
            if side == "short" and open_price >= stop:
                exit_index = index
                exit_price = open_price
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
    gross_per_share = exit_price - entry if side == "long" else entry - exit_price
    net_per_share = gross_per_share - commission_per_share
    net_pnl = net_per_share * shares
    equity_after = equity_before + net_pnl
    return Trade(
        strategy_key=strategy_key,
        session_date=session_date,
        motif=str(signal["motif"]),
        side=side,
        entry_index=entry_index,
        exit_index=exit_index,
        entry_time=session.timestamp[entry_index],
        exit_time=session.timestamp[exit_index],
        entry=round(entry, 6),
        exit=round(exit_price, 6),
        stop=round(stop, 6),
        target=round(target, 6),
        gross_per_share=round(gross_per_share, 6),
        commission_per_share=round(commission_per_share, 6),
        net_per_share=round(net_per_share, 6),
        shares=shares,
        notional=round(entry * shares, 2),
        equity_before=round(equity_before, 6),
        equity_after=round(equity_after, 6),
        net_pnl=round(net_pnl, 6),
        outcome=outcome,
        hold_minutes=max(0, exit_index - entry_index),
    )


def candidate_row(
    candidate: dict[str, Any],
    trades: list[Trade],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    recent_trades = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
    validation_metrics = summarize(validation_trades)
    recent_metrics = summarize(recent_trades)
    formal_pass = (
        all_metrics["trades"] > args.min_all_trades
        and validation_metrics["trades"] >= args.min_validation_trades
        and all_metrics["win_rate"] > args.target_win_rate
        and validation_metrics["win_rate"] > args.target_win_rate
        and all_metrics["payoff_ratio"] > args.target_payoff_ratio
        and validation_metrics["payoff_ratio"] > args.target_payoff_ratio
        and all_metrics["worst_day"] >= -args.daily_loss_limit - 1e-6
        and validation_metrics["worst_day"] >= -args.daily_loss_limit - 1e-6
        and all_metrics["avg_net_per_share"] > 0
        and validation_metrics["avg_net_per_share"] > 0
        and all_metrics["return_pct"] > 0
        and validation_metrics["total_net_pnl"] > 0
    )
    row = {
        "strategy_key": strategy_key_for(candidate),
        "formal_pass": formal_pass,
        "motif": candidate["motif"],
        "side": candidate["side"],
        "variant": candidate["variant"],
        "filter_spec": candidate["filter_spec"],
        "signal_count": candidate["signal_count"],
        "target_per_share": candidate["target_per_share"],
        "stop_per_share": candidate["stop_per_share"],
        "max_hold_minutes": candidate["max_hold_minutes"],
        "initial_capital": candidate["initial_capital"],
        "commission_per_share_side": candidate["commission_per_share_side"],
        "round_trip_commission_per_share": candidate["round_trip_commission_per_share"],
        "daily_loss_limit": candidate["daily_loss_limit"],
        "max_trades_per_day": candidate["max_trades_per_day"],
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    return row


def summarize(trades: list[Trade]) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_net_per_share": 0.0,
            "total_net_per_share": 0.0,
            "total_net_pnl": 0.0,
            "initial_capital": 0.0,
            "ending_equity": 0.0,
            "return_pct": 0.0,
            "profit_factor": 0.0,
            "avg_win_per_share": 0.0,
            "avg_loss_per_share": 0.0,
            "avg_win_pnl": 0.0,
            "avg_loss_pnl": 0.0,
            "payoff_ratio": 0.0,
            "payoff_ratio_per_share": 0.0,
            "max_drawdown": 0.0,
            "max_drawdown_pct": 0.0,
            "avg_hold_minutes": 0.0,
            "avg_shares": 0.0,
            "avg_notional": 0.0,
            "target_exits": 0,
            "stop_exits": 0,
            "time_exits": 0,
            "positive_days": 0,
            "negative_days": 0,
            "worst_day": 0.0,
        }
    wins = [trade.net_per_share for trade in trades if trade.net_pnl > 0]
    losses = [trade.net_per_share for trade in trades if trade.net_pnl <= 0]
    dollar_wins = [trade.net_pnl for trade in trades if trade.net_pnl > 0]
    dollar_losses = [trade.net_pnl for trade in trades if trade.net_pnl <= 0]
    gross_profit = sum(dollar_wins)
    gross_loss = -sum(dollar_losses)
    initial_capital = trades[0].equity_before
    peak = initial_capital
    max_dd = 0.0
    max_dd_pct = 0.0
    daily: dict[str, float] = defaultdict(float)
    for trade in trades:
        peak = max(peak, trade.equity_after)
        drawdown = trade.equity_after - peak
        max_dd = min(max_dd, drawdown)
        if peak > 0:
            max_dd_pct = min(max_dd_pct, drawdown / peak)
        daily[trade.session_date] += trade.net_pnl
    outcomes = Counter(trade.outcome for trade in trades)
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    avg_win_pnl = sum(dollar_wins) / len(dollar_wins) if dollar_wins else 0.0
    avg_loss_pnl = sum(dollar_losses) / len(dollar_losses) if dollar_losses else 0.0
    total_net_pnl = sum(trade.net_pnl for trade in trades)
    ending_equity = trades[-1].equity_after
    return {
        "trades": len(trades),
        "win_rate": len(dollar_wins) / len(trades),
        "avg_net_per_share": sum(trade.net_per_share for trade in trades) / len(trades),
        "total_net_per_share": sum(trade.net_per_share for trade in trades),
        "total_net_pnl": total_net_pnl,
        "initial_capital": initial_capital,
        "ending_equity": ending_equity,
        "return_pct": total_net_pnl / initial_capital if initial_capital > 0 else 0.0,
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0),
        "avg_win_per_share": avg_win,
        "avg_loss_per_share": avg_loss,
        "avg_win_pnl": avg_win_pnl,
        "avg_loss_pnl": avg_loss_pnl,
        "payoff_ratio": avg_win_pnl / abs(avg_loss_pnl) if avg_loss_pnl < 0 else 0.0,
        "payoff_ratio_per_share": avg_win / abs(avg_loss) if avg_loss < 0 else 0.0,
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd_pct,
        "avg_hold_minutes": sum(trade.hold_minutes for trade in trades) / len(trades),
        "avg_shares": sum(trade.shares for trade in trades) / len(trades),
        "avg_notional": sum(trade.notional for trade in trades) / len(trades),
        "target_exits": outcomes["target"],
        "stop_exits": outcomes["stop"] + outcomes["stop_gap_open"] + outcomes["ambiguous_stop"],
        "time_exits": outcomes["time_exit"],
        "positive_days": sum(1 for value in daily.values() if value > 0),
        "negative_days": sum(1 for value in daily.values() if value < 0),
        "worst_day": min([0.0, *daily.values()]),
    }


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    enough_sample = row["all_trades"] > 200 and row["validation_trades"] >= 60
    goal_shape = (
        row["all_trades"] > 200
        and row["all_win_rate"] > 0.60
        and row["all_payoff_ratio"] > 1.0
        and row["all_worst_day"] >= -500.0
    )
    return (
        bool(row["formal_pass"]),
        goal_shape,
        enough_sample,
        row["all_win_rate"],
        row["all_payoff_ratio"],
        row["all_trades"],
        row["all_return_pct"],
        row["all_total_net_pnl"],
        row["all_avg_net_per_share"],
        row["all_worst_day"],
        row["validation_payoff_ratio"],
        row["validation_return_pct"],
        row["validation_avg_net_per_share"],
        row["validation_win_rate"],
        row["all_profit_factor"],
        row["all_max_drawdown_pct"],
    )


def strategy_key_for(candidate: dict[str, Any]) -> str:
    return (
        f"{candidate['motif']}|{candidate['side']}|{candidate['variant']}|"
        f"{candidate['filter_spec']}|t={candidate['target_per_share']:.2f}|"
        f"s={candidate['stop_per_share']:.2f}|h={int(candidate['max_hold_minutes'])}"
    )


def validation_split_date(sessions: dict[str, Any]) -> str:
    dates = sorted(sessions)
    validation_count = max(30, len(dates) // 3)
    validation_count = min(validation_count, max(1, len(dates) - 1))
    return dates[-validation_count]


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(to_native(row) for row in rows)


def write_trades(path: Path, trades: list[Trade]) -> None:
    rows = [asdict(trade) for trade in trades]
    write_rows(path, rows)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]], trades: list[Trade]) -> None:
    top = rows[:10]
    lines = [
        "# TQQQ 1m Scalp Research",
        "",
        "## Data",
        "",
        f"- source: `{summary['data']}`",
        f"- RTH sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- train/validation split date: {summary['split_date']}",
        f"- signals: {summary['signals']}; tested candidates: {summary['tested_candidates']}",
        "",
        "## Assumptions",
        "",
        f"- initial capital: ${summary['assumptions']['initial_capital']:,.2f}",
        f"- position sizing: {summary['assumptions']['position_sizing']}",
        f"- daily loss circuit breaker: ${summary['assumptions']['daily_loss_limit']:,.2f}",
        f"- commission: ${summary['assumptions']['commission_per_share_side']:.2f}/share/side",
        f"- slippage: ${summary['assumptions']['slippage_per_share_side']:.2f}/share/side",
        "- ambiguous same-bar target+stop: stop first",
        f"- formal pass: {summary['assumptions']['formal_pass']}",
        "",
        "## Top Candidates",
        "",
    ]
    if not top:
        lines.append("No candidates produced trades.")
    else:
        lines.append(
            "| rank | pass | strategy | trades | win | payoff | worst day | return | net pnl | valid trades | valid win | valid payoff | valid net | max dd |"
        )
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for idx, row in enumerate(top, start=1):
            lines.append(
                f"| {idx} | {row['formal_pass']} | `{row['strategy_key']}` | "
                f"{row['all_trades']} | {row['all_win_rate']:.1%} | {row['all_payoff_ratio']:.2f} | "
                f"${row['all_worst_day']:,.2f} | {row['all_return_pct']:.2%} | "
                f"${row['all_total_net_pnl']:,.2f} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"{row['validation_payoff_ratio']:.2f} | "
                f"${row['validation_total_net_pnl']:,.2f} | {row['all_max_drawdown_pct']:.2%} |"
            )
    if trades:
        metrics = summarize(trades)
        outcomes = Counter(trade.outcome for trade in trades)
        lines.extend(
            [
                "",
                "## Current Top Trade Path",
                "",
                f"- trades: {metrics['trades']}, win rate: {metrics['win_rate']:.1%}",
                f"- payoff ratio: {metrics['payoff_ratio']:.2f}",
                f"- avg net/share: ${metrics['avg_net_per_share']:.4f}",
                f"- total net: ${metrics['total_net_pnl']:.2f}",
                f"- worst day: ${metrics['worst_day']:.2f}",
                f"- ending equity: ${metrics['ending_equity']:.2f}, return: {metrics['return_pct']:.2%}",
                f"- max drawdown: ${metrics['max_drawdown']:.2f} ({metrics['max_drawdown_pct']:.2%})",
                f"- outcomes: {dict(outcomes)}",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def value_at(values: Any, index: int) -> float:
    try:
        return float(values[index])
    except (TypeError, ValueError, IndexError):
        return math.nan


def previous_move_pct(session: Any, index: int, lookback: int) -> float:
    if index < lookback:
        return 0.0
    previous = float(session.close[index - lookback])
    return (float(session.close[index]) - previous) / max(previous, 1e-9)


def cents_label(value: float) -> str:
    return f"{int(round(value * 100)):02d}c"


def round_cent(value: float) -> float:
    return round(value + 1e-12, 2)


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


if __name__ == "__main__":
    raise SystemExit(main())
