from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable
from datetime import date, timedelta
from itertools import combinations, product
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

from nugget.strategy_research import COMMISSION_PER_SIDE, load_rth_sessions  # noqa: E402
from mine_scalp_idea_lab import group_signals  # noqa: E402
from mine_scalp_motifs import split_sessions_by_date  # noqa: E402
from stress_scalp_execution import backtest_execution_scenario, scenario_row, write_stress_trades  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_universal_feature_miner"
SPLIT_AT = "2026-01-01"
ROUND_TRIP_COMMISSION = COMMISSION_PER_SIDE * 2

SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "name": "baseline",
        "slippage_ticks_per_side": 0,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "one_tick",
        "slippage_ticks_per_side": 1,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "no_same_bar",
        "slippage_ticks_per_side": 0,
        "entry_delay_bars": 0,
        "no_same_bar_exit": True,
        "stop_gap_to_open": False,
    },
    {
        "name": "two_tick",
        "slippage_ticks_per_side": 2,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "delay_1bar_1tick",
        "slippage_ticks_per_side": 1,
        "entry_delay_bars": 1,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "full_conservative",
        "slippage_ticks_per_side": 1,
        "entry_delay_bars": 1,
        "no_same_bar_exit": True,
        "stop_gap_to_open": True,
    },
)


FilterFn = Callable[[pd.DataFrame], pd.Series]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine MNQ scalp candidates from all eligible minutes using causal feature filters."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reuse-signals", action="store_true")
    parser.add_argument("--entry-start-minute", type=int, default=575)
    parser.add_argument("--entry-cutoff-minute", type=int, default=920)
    parser.add_argument(
        "--confirmation-bars",
        type=int,
        default=0,
        help="Wait this many completed bars after the signal bar before next-open entry.",
    )
    parser.add_argument("--max-filter-depth", type=int, default=1)
    parser.add_argument("--min-signals", type=int, default=180)
    parser.add_argument("--min-all-trades", type=int, default=140)
    parser.add_argument("--min-validation-trades", type=int, default=40)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--review-min-win-rate", type=float, default=0.52)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--max-stop-points", type=float, default=32.0)
    parser.add_argument("--max-hold-minutes", type=int, default=5)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--realized-daily-loss-limit", type=float, default=65.0)
    parser.add_argument("--max-trades-per-day", type=int, default=2)
    parser.add_argument("--limit-filters", type=int, default=0)
    parser.add_argument(
        "--require-filter-category",
        action="append",
        default=[],
        help="Keep only filter sets containing at least one of the requested categories.",
    )
    parser.add_argument(
        "--require-filter-name-contains",
        action="append",
        default=[],
        help="Keep only filter sets containing at least one filter name substring.",
    )
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    signals_path = args.out_dir / "mnq_universal_scalp_signals.csv"
    if args.reuse_signals and signals_path.exists():
        signals = pd.read_csv(signals_path)
    else:
        signals = build_universal_signals(
            sessions,
            entry_start_minute=args.entry_start_minute,
            entry_cutoff_minute=args.entry_cutoff_minute,
            confirmation_bars=args.confirmation_bars,
        )
        signals.to_csv(signals_path, index=False)

    filter_sets = build_filter_sets(build_atomic_filters(), max_depth=args.max_filter_depth)
    filter_sets = restrict_filter_sets(
        filter_sets,
        required_categories=args.require_filter_category,
        required_name_contains=args.require_filter_name_contains,
    )
    if args.limit_filters > 0:
        filter_sets = filter_sets[: args.limit_filters]
    bracket_params = build_bracket_params(
        max_stop_points=args.max_stop_points,
        max_hold_minutes=args.max_hold_minutes,
    )

    rows: list[dict[str, Any]] = []
    best_trades: dict[str, Any] = {}
    best_key: tuple[Any, ...] | None = None
    total = len(filter_sets) * len(bracket_params)
    evaluated = 0
    skipped_thin = 0
    for filter_index, filter_set in enumerate(filter_sets, start=1):
        filtered = apply_filter_set(signals, filter_set)
        if len(filtered) < args.min_signals:
            skipped_thin += len(bracket_params)
            continue
        grouped = group_signals(filtered)
        filter_name = filter_set_name(filter_set)
        for params in bracket_params:
            evaluated += 1
            if evaluated == 1 or evaluated % 500 == 0:
                print(
                    f"universal scalp {evaluated}/{total} "
                    f"(filter {filter_index}/{len(filter_sets)}, signals={len(filtered)})",
                    flush=True,
                )
            candidate = candidate_params(filter_name, filter_set, params, args, len(filtered))
            scenario_metrics: dict[str, dict[str, Any]] = {}
            scenario_trades: dict[str, Any] = {}
            for scenario in SCENARIOS:
                trades = backtest_execution_scenario(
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
    candidates_path = args.out_dir / "mnq_universal_scalp_candidates.csv"
    write_rows(candidates_path, rows)

    trades_path = args.out_dir / "mnq_universal_scalp_top_trades.csv"
    if rows:
        top = rows[0]
        top_filter_set = parse_filter_set(top["filter_spec"])
        top_filtered = apply_filter_set(signals, top_filter_set)
        grouped = group_signals(top_filtered)
        top_trades = {}
        for scenario in SCENARIOS:
            top_trades[scenario["name"]] = backtest_execution_scenario(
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
        "signals": len(signals),
        "sessions": len(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "filter_sets": len(filter_sets),
        "bracket_params": len(bracket_params),
        "tested_candidates": len(rows),
        "skipped_thin_candidates": skipped_thin,
        "formal_robust_passes": sum(1 for row in rows if row["formal_robust_pass"]),
        "review_robust_passes": sum(1 for row in rows if row["review_robust_pass"]),
        "delay_resilient_passes": sum(1 for row in rows if row["delay_resilient_pass"]),
        "full_conservative_formal_passes": sum(1 for row in rows if row["full_conservative_formal_pass"]),
        "full_conservative_positive_rows": sum(1 for row in rows if row["positive_full_conservative"]),
        "all_scenario_positive_rows": sum(1 for row in rows if row["positive_all_scenarios"]),
        "target": {
            "entry_start_minute": args.entry_start_minute,
            "entry_cutoff_minute": args.entry_cutoff_minute,
            "confirmation_bars": args.confirmation_bars,
            "max_filter_depth": args.max_filter_depth,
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
            "require_filter_category": args.require_filter_category,
            "require_filter_name_contains": args.require_filter_name_contains,
            "round_trip_commission": ROUND_TRIP_COMMISSION,
        },
        "top_candidates": rows[:20],
        "output_files": {
            "signals": str(signals_path),
            "candidates": str(candidates_path),
            "top_trades": str(trades_path),
            "report": str(args.out_dir / "mnq_universal_scalp_report.md"),
        },
    }
    summary_path = args.out_dir / "mnq_universal_scalp_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n")
    write_report(args.out_dir / "mnq_universal_scalp_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_universal_signals(
    sessions: dict[str, Any],
    *,
    entry_start_minute: int,
    entry_cutoff_minute: int,
    confirmation_bars: int = 0,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    wait_bars = max(0, confirmation_bars)
    for session_date, session in sessions.items():
        cumulative_high = []
        cumulative_low = []
        running_high = -math.inf
        running_low = math.inf
        for index in range(len(session)):
            running_high = max(running_high, float(session.high[index]))
            running_low = min(running_low, float(session.low[index]))
            cumulative_high.append(running_high)
            cumulative_low.append(running_low)
        for signal_index in range(len(session) - wait_bars - 1):
            minute = int(session.minute[signal_index])
            if minute < entry_start_minute or minute >= entry_cutoff_minute:
                continue
            confirmation_index = signal_index + wait_bars
            entry_index = confirmation_index + 1
            base = signal_features(
                session,
                session_date,
                signal_index,
                entry_index,
                cumulative_high,
                cumulative_low,
                confirmation_index=confirmation_index,
            )
            for side in ("long", "short"):
                rows.append({**base, "side": side, "motif": "universal_feature_scalp", "variant": "all_minutes"})
    return pd.DataFrame(rows).sort_values(["session_date", "entry_index", "side"]).reset_index(drop=True)


def signal_features(
    session: Any,
    session_date: str,
    signal_index: int,
    entry_index: int,
    cumulative_high: list[float],
    cumulative_low: list[float],
    confirmation_index: int | None = None,
) -> dict[str, Any]:
    if confirmation_index is None:
        confirmation_index = signal_index
    high = float(session.high[signal_index])
    low = float(session.low[signal_index])
    close = float(session.close[signal_index])
    open_ = float(session.open[signal_index])
    confirmation_high = float(session.high[confirmation_index])
    confirmation_low = float(session.low[confirmation_index])
    confirmation_close = float(session.close[confirmation_index])
    confirmation_open = float(session.open[confirmation_index])
    confirmation_range = max(0.0, confirmation_high - confirmation_low)
    confirmation_close_pos = (
        0.5 if confirmation_range == 0.0 else (confirmation_close - confirmation_low) / confirmation_range
    )
    previous_index = max(0, signal_index - 1)
    prior_session_high = cumulative_high[previous_index]
    prior_session_low = cumulative_low[previous_index]
    fresh_high_break = max(0.0, high - prior_session_high) if signal_index > 0 else 0.0
    fresh_low_break = max(0.0, prior_session_low - low) if signal_index > 0 else 0.0
    signal_range = max(0.0, high - low)
    close_pos = 0.5 if signal_range == 0.0 else (close - low) / signal_range
    return {
        "session_date": session_date,
        "signal_time": session.timestamp[signal_index],
        "confirmation_time": session.timestamp[confirmation_index],
        "entry_time": session.timestamp[entry_index],
        "signal_index": signal_index,
        "confirmation_index": confirmation_index,
        "entry_index": entry_index,
        "confirmation_bars": confirmation_index - signal_index,
        "minute": int(session.minute[signal_index]),
        "lookback": 0,
        "threshold": 0.0,
        "entry": float(session.open[entry_index]),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "signal_range": signal_range,
        "close_pos": close_pos,
        "bar_move": close - open_,
        "confirmation_move": confirmation_close - close,
        "confirmation_bar_move": confirmation_close - confirmation_open,
        "confirmation_close_pos": confirmation_close_pos,
        "confirmation_body": safe_value(session.body, confirmation_index),
        "confirmation_volume_ratio": safe_value(session.volume_ratio_20, confirmation_index),
        "confirmation_vwap_distance": confirmation_close - safe_value(session.vwap, confirmation_index),
        "confirmation_ema_diff": safe_value(session.ema[9], confirmation_index)
        - safe_value(session.ema[21], confirmation_index),
        "body": safe_value(session.body, signal_index),
        "lower_wick": safe_value(session.lower_wick, signal_index),
        "upper_wick": safe_value(session.upper_wick, signal_index),
        "volume_ratio": safe_value(session.volume_ratio_20, signal_index),
        "vwap_distance": close - safe_value(session.vwap, signal_index),
        "ema_diff": safe_value(session.ema[9], signal_index) - safe_value(session.ema[21], signal_index),
        "distance_to_prior_session_high": prior_session_high - close,
        "distance_to_prior_session_low": close - prior_session_low,
        "fresh_high_break": fresh_high_break,
        "fresh_low_break": fresh_low_break,
        "failed_high_break": fresh_high_break if fresh_high_break > 0.0 and close < prior_session_high else 0.0,
        "failed_low_break": fresh_low_break if fresh_low_break > 0.0 and close > prior_session_low else 0.0,
        "available_opening_range": cumulative_high[signal_index] - cumulative_low[signal_index],
        "session_move_to_signal": close - float(session.open[0]),
        "prev_3_move": previous_move(session, signal_index, 3),
        "prev_5_move": previous_move(session, signal_index, 5),
        "prev_10_move": previous_move(session, signal_index, 10),
        "prev_30_move": previous_move(session, signal_index, 30),
    }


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


def build_atomic_filters() -> list[dict[str, Any]]:
    return [
        spec("post_open", "time", lambda f: f["minute"].between(575, 629)),
        spec("morning", "time", lambda f: f["minute"].between(590, 689)),
        spec("midday", "time", lambda f: f["minute"].between(660, 809)),
        spec("afternoon", "time", lambda f: f["minute"].between(720, 919)),
        spec("or80", "or", lambda f: f["available_opening_range"] >= 80.0),
        spec("or120", "or", lambda f: f["available_opening_range"] >= 120.0),
        spec("or160", "or", lambda f: f["available_opening_range"] >= 160.0),
        spec("or80_180", "or", lambda f: (f["available_opening_range"] >= 80.0) & (f["available_opening_range"] < 180.0)),
        spec("session_momo40", "session_move", side_aligned("session_move_to_signal", 40.0, "momentum")),
        spec("session_momo80", "session_move", side_aligned("session_move_to_signal", 80.0, "momentum")),
        spec("session_revert40", "session_move", side_aligned("session_move_to_signal", 40.0, "reversal")),
        spec("session_revert80", "session_move", side_aligned("session_move_to_signal", 80.0, "reversal")),
        spec("prev3_momo8", "prev3", side_aligned("prev_3_move", 8.0, "momentum")),
        spec("prev3_revert8", "prev3", side_aligned("prev_3_move", 8.0, "reversal")),
        spec("prev10_momo20", "prev10", side_aligned("prev_10_move", 20.0, "momentum")),
        spec("prev10_momo40", "prev10", side_aligned("prev_10_move", 40.0, "momentum")),
        spec("prev10_revert20", "prev10", side_aligned("prev_10_move", 20.0, "reversal")),
        spec("prev10_revert40", "prev10", side_aligned("prev_10_move", 40.0, "reversal")),
        spec("prev30_momo60", "prev30", side_aligned("prev_30_move", 60.0, "momentum")),
        spec("prev30_revert60", "prev30", side_aligned("prev_30_move", 60.0, "reversal")),
        spec("vwap_align", "vwap", side_aligned("vwap_distance", 0.0, "momentum")),
        spec("vwap_against", "vwap", side_aligned("vwap_distance", 0.0, "reversal")),
        spec("ema_align", "ema", side_aligned("ema_diff", 0.0, "momentum")),
        spec("ema_against", "ema", side_aligned("ema_diff", 0.0, "reversal")),
        spec("wick_reversal8", "wick", wick_reversal(8.0)),
        spec("wick_reversal12", "wick", wick_reversal(12.0)),
        spec("wick_reversal16", "wick", wick_reversal(16.0)),
        spec("near_extreme_momo8", "session_extreme", near_extreme(8.0, "momentum")),
        spec("near_extreme_momo16", "session_extreme", near_extreme(16.0, "momentum")),
        spec("near_extreme_revert8", "session_extreme", near_extreme(8.0, "reversal")),
        spec("near_extreme_revert16", "session_extreme", near_extreme(16.0, "reversal")),
        spec("fresh_extreme_momo4", "session_break", fresh_extreme_momentum(4.0)),
        spec("fresh_extreme_momo8", "session_break", fresh_extreme_momentum(8.0)),
        spec("failed_extreme_revert4", "session_sweep", failed_extreme_reversal(4.0)),
        spec("failed_extreme_revert8", "session_sweep", failed_extreme_reversal(8.0)),
        spec("confirm_momo4", "confirmation_move", side_aligned("confirmation_move", 4.0, "momentum")),
        spec("confirm_momo8", "confirmation_move", side_aligned("confirmation_move", 8.0, "momentum")),
        spec("confirm_body_ge4", "confirmation_body", lambda f: f["confirmation_body"] >= 4.0),
        spec("confirm_body_ge8", "confirmation_body", lambda f: f["confirmation_body"] >= 8.0),
        spec("confirm_strong_close", "confirmation_close_pos", lambda f: ((f["side"] == "long") & (f["confirmation_close_pos"] >= 0.70)) | ((f["side"] == "short") & (f["confirmation_close_pos"] <= 0.30))),
        spec("strong_close", "close_pos", lambda f: ((f["side"] == "long") & (f["close_pos"] >= 0.70)) | ((f["side"] == "short") & (f["close_pos"] <= 0.30))),
        spec("weak_close", "close_pos", lambda f: ((f["side"] == "long") & (f["close_pos"] <= 0.30)) | ((f["side"] == "short") & (f["close_pos"] >= 0.70))),
        spec("vol120", "volume", lambda f: f["volume_ratio"] >= 1.20),
        spec("vol150", "volume", lambda f: f["volume_ratio"] >= 1.50),
        spec("vol_calm120", "volume", lambda f: f["volume_ratio"] <= 1.20),
        spec("body_le16", "body", lambda f: f["body"] <= 16.0),
        spec("body_ge8", "body", lambda f: f["body"] >= 8.0),
    ]


def spec(name: str, category: str, fn: FilterFn) -> dict[str, Any]:
    return {"name": name, "category": category, "fn": fn}


def side_aligned(column: str, threshold: float, mode: str) -> FilterFn:
    def apply(frame: pd.DataFrame) -> pd.Series:
        values = frame[column]
        if mode == "momentum":
            return ((frame["side"] == "long") & (values >= threshold)) | (
                (frame["side"] == "short") & (values <= -threshold)
            )
        return ((frame["side"] == "long") & (values <= -threshold)) | (
            (frame["side"] == "short") & (values >= threshold)
        )

    return apply


def wick_reversal(threshold: float) -> FilterFn:
    def apply(frame: pd.DataFrame) -> pd.Series:
        return ((frame["side"] == "long") & (frame["lower_wick"] >= threshold)) | (
            (frame["side"] == "short") & (frame["upper_wick"] >= threshold)
        )

    return apply


def near_extreme(threshold: float, mode: str) -> FilterFn:
    def apply(frame: pd.DataFrame) -> pd.Series:
        if mode == "momentum":
            return ((frame["side"] == "long") & (frame["distance_to_prior_session_high"] <= threshold)) | (
                (frame["side"] == "short") & (frame["distance_to_prior_session_low"] <= threshold)
            )
        return ((frame["side"] == "long") & (frame["distance_to_prior_session_low"] <= threshold)) | (
            (frame["side"] == "short") & (frame["distance_to_prior_session_high"] <= threshold)
        )

    return apply


def fresh_extreme_momentum(threshold: float) -> FilterFn:
    def apply(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["side"] == "long")
            & (frame["fresh_high_break"] >= threshold)
            & (frame["distance_to_prior_session_high"] <= 0.0)
        ) | (
            (frame["side"] == "short")
            & (frame["fresh_low_break"] >= threshold)
            & (frame["distance_to_prior_session_low"] <= 0.0)
        )

    return apply


def failed_extreme_reversal(threshold: float) -> FilterFn:
    def apply(frame: pd.DataFrame) -> pd.Series:
        return ((frame["side"] == "long") & (frame["failed_low_break"] >= threshold)) | (
            (frame["side"] == "short") & (frame["failed_high_break"] >= threshold)
        )

    return apply


def build_filter_sets(filters: list[dict[str, Any]], max_depth: int) -> list[list[dict[str, Any]]]:
    rows: list[list[dict[str, Any]]] = []
    side_filters = [
        spec("long", "side", lambda f: f["side"] == "long"),
        spec("short", "side", lambda f: f["side"] == "short"),
    ]
    for side_filter in side_filters:
        rows.append([side_filter])
        for depth in range(1, max(0, max_depth) + 1):
            for combo in combinations(filters, depth):
                categories = [item["category"] for item in combo]
                if len(categories) != len(set(categories)):
                    continue
                rows.append([side_filter, *combo])
    return rows


def restrict_filter_sets(
    filter_sets: list[list[dict[str, Any]]],
    *,
    required_categories: list[str],
    required_name_contains: list[str],
) -> list[list[dict[str, Any]]]:
    category_set = {category for category in required_categories if category}
    name_needles = tuple(needle for needle in required_name_contains if needle)
    if not category_set and not name_needles:
        return filter_sets

    rows = []
    for filter_set in filter_sets:
        category_match = not category_set or any(item["category"] in category_set for item in filter_set)
        name_match = not name_needles or any(
            needle in item["name"] for item in filter_set for needle in name_needles
        )
        if category_match and name_match:
            rows.append(filter_set)
    return rows


def apply_filter_set(frame: pd.DataFrame, filters: list[dict[str, Any]]) -> pd.DataFrame:
    subset = frame
    for item in filters:
        subset = subset[item["fn"](subset)]
        if subset.empty:
            break
    return subset.sort_values(["session_date", "entry_index", "side"]).reset_index(drop=True)


def filter_set_name(filters: list[dict[str, Any]]) -> str:
    return "+".join(item["name"] for item in filters)


def parse_filter_set(value: str) -> list[dict[str, Any]]:
    by_name = {item["name"]: item for item in build_atomic_filters()}
    by_name["long"] = spec("long", "side", lambda f: f["side"] == "long")
    by_name["short"] = spec("short", "side", lambda f: f["side"] == "short")
    return [by_name[name] for name in value.split("+") if name in by_name]


def candidate_params(
    filter_name: str,
    filters: list[dict[str, Any]],
    params: dict[str, Any],
    args: argparse.Namespace,
    signal_count: int,
) -> dict[str, Any]:
    filter_key = (
        f"universal_feature_scalp|{filter_name}|"
        f"target={params['target_points']}|stop={params['stop_points']}|hold={params['max_hold_minutes']}"
    )
    if args.confirmation_bars > 0:
        filter_key = f"{filter_key}|confirm={args.confirmation_bars}"
    return {
        "filter_key": filter_key,
        "filter_spec": filter_name,
        "filter_categories": "+".join(item["category"] for item in filters),
        "motif": "universal_feature_scalp",
        "variant": "all_minutes",
        "side": filters[0]["name"],
        "lookback": 0,
        "threshold": 0.0,
        "entry_start_minute": args.entry_start_minute,
        "entry_cutoff_minute": args.entry_cutoff_minute,
        "confirmation_bars": args.confirmation_bars,
        "signal_count": signal_count,
        "target_points": params["target_points"],
        "stop_points": params["stop_points"],
        "max_hold_minutes": params["max_hold_minutes"],
        "target_stop_ratio": params["target_stop_ratio"],
    }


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

    core_names = ("one_tick", "no_same_bar", "two_tick")
    delay_names = ("one_tick", "no_same_bar", "delay_1bar_1tick")
    extended_names = ("one_tick", "no_same_bar", "two_tick", "delay_1bar_1tick")
    all_names = (*extended_names, "full_conservative")
    row["formal_robust_pass"] = all(scenario_passes[name] for name in core_names)
    row["delay_resilient_pass"] = all(scenario_passes[name] for name in delay_names)
    row["full_conservative_formal_pass"] = scenario_passes["full_conservative"]
    row["review_robust_pass"] = review_pass(metrics, args, core_names)
    row["scenario_pass_count"] = sum(1 for passed in scenario_passes.values() if passed)
    row["min_core_avg_net_pnl"] = round(min(float(metrics[name]["all_avg_net_pnl"]) for name in extended_names), 4)
    row["min_core_validation_avg_net_pnl"] = round(
        min(float(metrics[name]["validation_avg_net_pnl"]) for name in extended_names),
        4,
    )
    row["min_core_win_rate"] = round(min(float(metrics[name]["all_win_rate"]) for name in extended_names), 4)
    row["min_all_scenario_avg_net_pnl"] = round(min(float(metrics[name]["all_avg_net_pnl"]) for name in all_names), 4)
    row["min_all_scenario_validation_avg_net_pnl"] = round(
        min(float(metrics[name]["validation_avg_net_pnl"]) for name in all_names),
        4,
    )
    row["min_core_recent_total_net_pnl"] = round(
        min(float(metrics[name]["recent_total_net_pnl"]) for name in core_names),
        4,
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
        row.get("delay_resilient_pass", False),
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
        "# MNQ Universal Feature Scalp Miner Report",
        "",
        "## Conclusion",
        "",
        conclusion(summary, top),
        "",
        "This miner treats each eligible 1-minute bar as a potential next-bar entry and applies only causal feature filters: time window, available opening range, session move, prior moves, VWAP/EMA position, wick/body shape, close location, volume ratio, and optional confirmation-bar behavior.",
        "",
        "## Summary",
        "",
        f"- Signals: {summary['signals']}",
        f"- Filter sets: {summary['filter_sets']}",
        f"- Bracket params: {summary['bracket_params']}",
        f"- Tested candidates: {summary['tested_candidates']}",
        f"- Path controls: max trades/day={summary['target']['max_trades_per_day']}, realized daily loss limit=${summary['target']['realized_daily_loss_limit']:g}, floating loss cap=${summary['target']['max_daily_floating_loss']:g}",
        f"- Confirmation bars before next-open entry: {summary['target'].get('confirmation_bars', 0)}",
        f"- Formal robust passes: {summary['formal_robust_passes']}",
        f"- Review robust passes: {summary['review_robust_passes']}",
        f"- Delay-resilient passes: {summary['delay_resilient_passes']}",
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
            "This is a broad scan, so the first question is whether the rule still earns under delayed entry and full-conservative replay. If it only wins because it enters immediately on the next open and exits inside the same minute, it is a path artifact.",
            "",
            "## Artifacts",
            "",
            f"- Signals: `{summary['output_files']['signals']}`",
            f"- Candidates: `{summary['output_files']['candidates']}`",
            f"- Top trades: `{summary['output_files']['top_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion(summary: dict[str, Any], top: dict[str, Any] | None) -> str:
    if summary["full_conservative_formal_passes"] > 0:
        return "At least one all-minute causal feature scalp survives full-conservative formal replay; it needs visual review and broader stress before promotion."
    if summary["delay_resilient_passes"] > 0:
        return "At least one all-minute causal feature scalp survives the delayed-entry formal gate, but full-conservative execution remains the binding risk."
    if summary["full_conservative_positive_rows"] > 0:
        return "No formal scalp emerges, but at least one all-minute causal feature row stays positive under full-conservative all/validation/recent replay."
    if top:
        return "The universal feature scan did not find a deployable scalp; the best row still fails one of the realistic execution gates."
    return "No candidates were evaluated."


def format_candidate(row: dict[str, Any] | None) -> str:
    if not row:
        return "- None"
    return "\n".join(
        [
            f"- Filter: `{row['filter_key']}`",
            f"- Signals: {int(row['signal_count'])} | target/stop/hold: {row['target_points']}/{row['stop_points']}/{row['max_hold_minutes']}",
            f"- Flags: formal={row['formal_robust_pass']}, delay={row['delay_resilient_pass']}, full_conservative_formal={row['full_conservative_formal_pass']}, full_conservative_positive={row['positive_full_conservative']}, all_scenario_positive={row['positive_all_scenarios']}",
            f"- One tick: {scenario_text(row, 'one_tick')}",
            f"- No same-bar: {scenario_text(row, 'no_same_bar')}",
            f"- Two tick: {scenario_text(row, 'two_tick')}",
            f"- Delay 1bar + 1tick: {scenario_text(row, 'delay_1bar_1tick')}",
            f"- Full conservative: {scenario_text(row, 'full_conservative')}",
        ]
    )


def format_compact_candidate(index: int, row: dict[str, Any]) -> str:
    return (
        f"- {index}. `{row['filter_spec']}` target={row['target_points']}/stop={row['stop_points']}/hold={row['max_hold_minutes']} "
        f"| formal={row['formal_robust_pass']} delay={row['delay_resilient_pass']} full_cons={row['full_conservative_formal_pass']} "
        f"| min_all_avg=${row['min_all_scenario_avg_net_pnl']:.2f} full_cons_avg=${float(row['full_conservative_all_avg_net_pnl']):.2f}"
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
