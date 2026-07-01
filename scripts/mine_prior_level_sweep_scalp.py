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

from nugget.strategy_research import COMMISSION_PER_SIDE, RTH_START_MINUTE, load_rth_sessions  # noqa: E402
from mine_scalp_idea_lab import group_signals  # noqa: E402
from mine_scalp_motifs import split_sessions_by_date  # noqa: E402
from mine_universal_scalp_features import (  # noqa: E402
    SCENARIOS,
    build_bracket_params,
    combined_row,
    scenario_text,
    to_native,
    write_rows,
)
from stress_scalp_execution import backtest_execution_scenario, scenario_row, write_stress_trades  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_prior_level_sweep"
SPLIT_AT = "2026-01-01"
ROUND_TRIP_COMMISSION = COMMISSION_PER_SIDE * 2

FilterFn = Callable[[pd.DataFrame], pd.Series]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine MNQ scalps around prior RTH high/low/close liquidity levels."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reuse-signals", action="store_true")
    parser.add_argument("--entry-start-minute", type=int, default=RTH_START_MINUTE + 5)
    parser.add_argument("--entry-cutoff-minute", type=int, default=920)
    parser.add_argument("--max-filter-depth", type=int, default=1)
    parser.add_argument("--min-signals", type=int, default=120)
    parser.add_argument("--min-all-trades", type=int, default=120)
    parser.add_argument("--min-validation-trades", type=int, default=35)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--review-min-win-rate", type=float, default=0.52)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--max-stop-points", type=float, default=32.0)
    parser.add_argument("--max-hold-minutes", type=int, default=5)
    parser.add_argument("--time-cut-minutes", type=int, default=0)
    parser.add_argument("--time-cut-min-progress-points", type=float, default=-999999.0)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--realized-daily-loss-limit", type=float, default=65.0)
    parser.add_argument("--max-trades-per-day", type=int, default=2)
    parser.add_argument("--limit-base-groups", type=int, default=0)
    parser.add_argument("--limit-filters", type=int, default=0)
    parser.add_argument("--limit-brackets", type=int, default=0)
    parser.add_argument("--motif", help="Optional exact motif to evaluate.")
    parser.add_argument("--side", choices=("long", "short"), help="Optional exact side to evaluate.")
    parser.add_argument("--variant", help="Optional exact variant to evaluate.")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    signals_path = args.out_dir / "mnq_prior_level_sweep_signals.csv"
    if args.reuse_signals and signals_path.exists():
        signals = pd.read_csv(signals_path)
    else:
        signals = build_prior_level_signals(
            sessions,
            entry_start_minute=args.entry_start_minute,
            entry_cutoff_minute=args.entry_cutoff_minute,
        )
        signals.to_csv(signals_path, index=False)

    base_groups = build_base_groups(signals, min_signals=args.min_signals)
    base_groups = filter_base_groups(
        base_groups,
        motif=args.motif,
        side=args.side,
        variant=args.variant,
    )
    if args.limit_base_groups > 0:
        base_groups = base_groups[: args.limit_base_groups]
    filter_sets = build_filter_sets(build_atomic_filters(), max_depth=args.max_filter_depth)
    if args.limit_filters > 0:
        filter_sets = filter_sets[: args.limit_filters]
    bracket_params = build_bracket_params(
        max_stop_points=args.max_stop_points,
        max_hold_minutes=args.max_hold_minutes,
    )
    if args.limit_brackets > 0:
        bracket_params = bracket_params[: args.limit_brackets]

    rows: list[dict[str, Any]] = []
    best_trades: dict[str, Any] = {}
    best_key: tuple[Any, ...] | None = None
    total = len(base_groups) * len(filter_sets) * len(bracket_params)
    evaluated = 0
    skipped_thin = 0
    for base_index, base in enumerate(base_groups, start=1):
        base_frame = select_base_group(signals, base)
        for filter_index, filter_set in enumerate(filter_sets, start=1):
            filtered = apply_filter_set(base_frame, filter_set)
            if len(filtered) < args.min_signals:
                skipped_thin += len(bracket_params)
                continue
            grouped = group_signals(filtered)
            filter_name = filter_set_name(filter_set)
            for params in bracket_params:
                evaluated += 1
                if evaluated == 1 or evaluated % 500 == 0:
                    print(
                        f"prior-level scalp {evaluated}/{total} "
                        f"(base {base_index}/{len(base_groups)}, filter {filter_index}/{len(filter_sets)}, "
                        f"signals={len(filtered)})",
                        flush=True,
                    )
                candidate = candidate_params(base, filter_name, filter_set, params, args, len(filtered))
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
                key = prior_level_sort_key(row)
                if best_key is None or key > best_key:
                    best_key = key
                    best_trades = scenario_trades

    rows.sort(key=prior_level_sort_key, reverse=True)
    candidates_path = args.out_dir / "mnq_prior_level_sweep_candidates.csv"
    write_rows(candidates_path, rows)

    trades_path = args.out_dir / "mnq_prior_level_sweep_top_trades.csv"
    if rows:
        top = rows[0]
        top_base = {
            "motif": top["motif"],
            "side": top["side"],
            "variant": top["variant"],
        }
        top_filtered = apply_filter_set(select_base_group(signals, top_base), parse_filter_set(top["filter_spec"]))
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
        "base_groups": len(base_groups),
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
            "min_signals": args.min_signals,
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "review_min_win_rate": args.review_min_win_rate,
            "target_avg_net_pnl": args.target_avg_net_pnl,
            "round_trip_commission": ROUND_TRIP_COMMISSION,
            "max_daily_floating_loss": args.max_daily_floating_loss,
            "realized_daily_loss_limit": args.realized_daily_loss_limit,
            "max_trades_per_day": args.max_trades_per_day,
            "max_stop_points": args.max_stop_points,
            "max_hold_minutes": args.max_hold_minutes,
            "time_cut_minutes": args.time_cut_minutes,
            "time_cut_min_progress_points": args.time_cut_min_progress_points,
        },
        "base_group_counts": base_groups[:30],
        "top_candidates": rows[:20],
        "output_files": {
            "signals": str(signals_path),
            "candidates": str(candidates_path),
            "top_trades": str(trades_path),
            "report": str(args.out_dir / "mnq_prior_level_sweep_report.md"),
        },
    }
    summary_path = args.out_dir / "mnq_prior_level_sweep_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n")
    write_report(args.out_dir / "mnq_prior_level_sweep_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_prior_level_signals(
    sessions: dict[str, Any],
    *,
    entry_start_minute: int,
    entry_cutoff_minute: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    sorted_dates = sorted(sessions)
    for date_index in range(1, len(sorted_dates)):
        session_date = sorted_dates[date_index]
        previous = sessions[sorted_dates[date_index - 1]]
        session = sessions[session_date]
        prior = prior_session_levels(previous)
        cumulative_high, cumulative_low = cumulative_ranges(session)
        for signal_index in range(2, len(session) - 1):
            minute = int(session.minute[signal_index])
            if minute < entry_start_minute or minute >= entry_cutoff_minute:
                continue
            base = signal_features(
                session,
                session_date,
                signal_index,
                prior,
                cumulative_high,
                cumulative_low,
            )
            add_sweep_reclaim_signals(rows, seen, base, session, signal_index, prior)
            add_breakout_impulse_signals(rows, seen, base, session, signal_index, prior)
            add_prior_close_reclaim_signals(rows, seen, base, session, signal_index, prior)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["session_date", "entry_index", "motif", "variant"]).reset_index(drop=True)


def prior_session_levels(session: Any) -> dict[str, float]:
    high = float(max(session.high))
    low = float(min(session.low))
    open_ = float(session.open[0])
    close = float(session.close[-1])
    return {
        "prior_high": high,
        "prior_low": low,
        "prior_open": open_,
        "prior_close": close,
        "prior_mid": (high + low) / 2.0,
        "prior_range": high - low,
    }


def cumulative_ranges(session: Any) -> tuple[list[float], list[float]]:
    highs: list[float] = []
    lows: list[float] = []
    running_high = -math.inf
    running_low = math.inf
    for index in range(len(session)):
        running_high = max(running_high, float(session.high[index]))
        running_low = min(running_low, float(session.low[index]))
        highs.append(running_high)
        lows.append(running_low)
    return highs, lows


def signal_features(
    session: Any,
    session_date: str,
    signal_index: int,
    prior: dict[str, float],
    cumulative_high: list[float],
    cumulative_low: list[float],
) -> dict[str, Any]:
    entry_index = signal_index + 1
    high = float(session.high[signal_index])
    low = float(session.low[signal_index])
    close = float(session.close[signal_index])
    open_ = float(session.open[signal_index])
    signal_range = max(0.0, high - low)
    close_pos = 0.5 if signal_range == 0.0 else (close - low) / signal_range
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
        "close_pos": close_pos,
        "bar_move": close - open_,
        "body": safe_value(session.body, signal_index),
        "lower_wick": safe_value(session.lower_wick, signal_index),
        "upper_wick": safe_value(session.upper_wick, signal_index),
        "volume_ratio": safe_value(session.volume_ratio_20, signal_index),
        "vwap_distance": close - safe_value(session.vwap, signal_index),
        "ema_diff": safe_value(session.ema[9], signal_index) - safe_value(session.ema[21], signal_index),
        "available_opening_range": cumulative_high[signal_index] - cumulative_low[signal_index],
        "session_move_to_signal": close - float(session.open[0]),
        "prev_3_move": previous_move(session, signal_index, 3),
        "prev_10_move": previous_move(session, signal_index, 10),
        "prev_30_move": previous_move(session, signal_index, 30),
        "gap_from_prior_close": float(session.open[0]) - prior["prior_close"],
        **prior,
    }


def add_sweep_reclaim_signals(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    session: Any,
    signal_index: int,
    prior: dict[str, float],
) -> None:
    close = float(session.close[signal_index])
    open_ = float(session.open[signal_index])
    low = float(session.low[signal_index])
    high = float(session.high[signal_index])
    lower_wick = safe_value(session.lower_wick, signal_index)
    upper_wick = safe_value(session.upper_wick, signal_index)
    for buffer_points, min_wick in product((0.0, 2.0, 4.0, 8.0, 12.0), (0.0, 4.0, 8.0, 12.0)):
        if (
            low <= prior["prior_low"] - buffer_points
            and close > prior["prior_low"]
            and close >= open_
            and lower_wick >= min_wick
        ):
            add_signal(
                rows,
                seen,
                base,
                "prior_rth_sweep_reclaim",
                "long",
                f"prevlow_buf{buffer_points:g}_wick{min_wick:g}",
                lookback=1,
                threshold=buffer_points,
                level_kind="prior_low",
                level_price=prior["prior_low"],
            )
        if (
            high >= prior["prior_high"] + buffer_points
            and close < prior["prior_high"]
            and close <= open_
            and upper_wick >= min_wick
        ):
            add_signal(
                rows,
                seen,
                base,
                "prior_rth_sweep_reclaim",
                "short",
                f"prevhigh_buf{buffer_points:g}_wick{min_wick:g}",
                lookback=1,
                threshold=buffer_points,
                level_kind="prior_high",
                level_price=prior["prior_high"],
            )


def add_breakout_impulse_signals(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    session: Any,
    signal_index: int,
    prior: dict[str, float],
) -> None:
    close = float(session.close[signal_index])
    previous_close = float(session.close[signal_index - 1])
    open_ = float(session.open[signal_index])
    body = safe_value(session.body, signal_index)
    for buffer_points, min_body in product((0.0, 2.0, 4.0, 8.0, 12.0), (0.0, 4.0, 8.0, 12.0)):
        high_trigger = prior["prior_high"] + buffer_points
        low_trigger = prior["prior_low"] - buffer_points
        if previous_close <= high_trigger and close > high_trigger and close >= open_ and body >= min_body:
            add_signal(
                rows,
                seen,
                base,
                "prior_rth_breakout_impulse",
                "long",
                f"prevhigh_buf{buffer_points:g}_body{min_body:g}",
                lookback=1,
                threshold=buffer_points,
                level_kind="prior_high",
                level_price=prior["prior_high"],
            )
        if previous_close >= low_trigger and close < low_trigger and close <= open_ and body >= min_body:
            add_signal(
                rows,
                seen,
                base,
                "prior_rth_breakout_impulse",
                "short",
                f"prevlow_buf{buffer_points:g}_body{min_body:g}",
                lookback=1,
                threshold=buffer_points,
                level_kind="prior_low",
                level_price=prior["prior_low"],
            )


def add_prior_close_reclaim_signals(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    session: Any,
    signal_index: int,
    prior: dict[str, float],
) -> None:
    close = float(session.close[signal_index])
    open_ = float(session.open[signal_index])
    low = float(session.low[signal_index])
    high = float(session.high[signal_index])
    lower_wick = safe_value(session.lower_wick, signal_index)
    upper_wick = safe_value(session.upper_wick, signal_index)
    for excursion, min_wick in product((8.0, 16.0, 24.0, 32.0), (0.0, 4.0, 8.0)):
        if (
            low <= prior["prior_close"] - excursion
            and close > prior["prior_close"]
            and close >= open_
            and lower_wick >= min_wick
        ):
            add_signal(
                rows,
                seen,
                base,
                "prior_close_reclaim",
                "long",
                f"prevclose_exc{excursion:g}_wick{min_wick:g}",
                lookback=1,
                threshold=excursion,
                level_kind="prior_close",
                level_price=prior["prior_close"],
            )
        if (
            high >= prior["prior_close"] + excursion
            and close < prior["prior_close"]
            and close <= open_
            and upper_wick >= min_wick
        ):
            add_signal(
                rows,
                seen,
                base,
                "prior_close_reclaim",
                "short",
                f"prevclose_exc{excursion:g}_wick{min_wick:g}",
                lookback=1,
                threshold=excursion,
                level_kind="prior_close",
                level_price=prior["prior_close"],
            )


def add_signal(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    base: dict[str, Any],
    motif: str,
    side: str,
    variant: str,
    *,
    lookback: int,
    threshold: float,
    level_kind: str,
    level_price: float,
) -> None:
    key = (motif, side, variant, base["session_date"], base["signal_index"], base["entry_index"])
    if key in seen:
        return
    seen.add(key)
    rows.append(
        {
            **base,
            "motif": motif,
            "side": side,
            "variant": variant,
            "lookback": lookback,
            "threshold": threshold,
            "level_kind": level_kind,
            "level_price": level_price,
            "level_distance": float(base["close"]) - level_price,
        }
    )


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


def filter_base_groups(
    base_groups: list[dict[str, Any]],
    *,
    motif: str | None,
    side: str | None,
    variant: str | None,
) -> list[dict[str, Any]]:
    rows = base_groups
    if motif:
        rows = [row for row in rows if row["motif"] == motif]
    if side:
        rows = [row for row in rows if row["side"] == side]
    if variant:
        rows = [row for row in rows if row["variant"] == variant]
    return rows


def select_base_group(signals: pd.DataFrame, base: dict[str, Any]) -> pd.DataFrame:
    return signals[
        (signals["motif"] == base["motif"])
        & (signals["side"] == base["side"])
        & (signals["variant"] == base["variant"])
    ].sort_values(["session_date", "entry_index"]).reset_index(drop=True)


def build_atomic_filters() -> list[dict[str, Any]]:
    return [
        spec("all", "time", lambda f: f["minute"].between(RTH_START_MINUTE + 5, 919)),
        spec("post_open", "time", lambda f: f["minute"].between(575, 629)),
        spec("morning", "time", lambda f: f["minute"].between(590, 689)),
        spec("midday", "time", lambda f: f["minute"].between(660, 809)),
        spec("afternoon", "time", lambda f: f["minute"].between(720, 919)),
        spec("prior_range80", "prior_range", lambda f: f["prior_range"] >= 80.0),
        spec("prior_range120", "prior_range", lambda f: f["prior_range"] >= 120.0),
        spec("prior_range160", "prior_range", lambda f: f["prior_range"] >= 160.0),
        spec(
            "prior_range80_180",
            "prior_range",
            lambda f: (f["prior_range"] >= 80.0) & (f["prior_range"] < 180.0),
        ),
        spec("or80", "or", lambda f: f["available_opening_range"] >= 80.0),
        spec("or120", "or", lambda f: f["available_opening_range"] >= 120.0),
        spec("session_momo40", "session_move", side_aligned("session_move_to_signal", 40.0, "momentum")),
        spec("session_revert40", "session_move", side_aligned("session_move_to_signal", 40.0, "reversal")),
        spec("prev10_momo20", "prev10", side_aligned("prev_10_move", 20.0, "momentum")),
        spec("prev10_revert20", "prev10", side_aligned("prev_10_move", 20.0, "reversal")),
        spec("gap_momo20", "gap", side_aligned("gap_from_prior_close", 20.0, "momentum")),
        spec("gap_revert20", "gap", side_aligned("gap_from_prior_close", 20.0, "reversal")),
        spec("vwap_align", "vwap", side_aligned("vwap_distance", 0.0, "momentum")),
        spec("vwap_against", "vwap", side_aligned("vwap_distance", 0.0, "reversal")),
        spec("ema_align", "ema", side_aligned("ema_diff", 0.0, "momentum")),
        spec("ema_against", "ema", side_aligned("ema_diff", 0.0, "reversal")),
        spec("wick8", "wick", wick_aligned(8.0)),
        spec("wick12", "wick", wick_aligned(12.0)),
        spec(
            "strong_close",
            "close_pos",
            lambda f: ((f["side"] == "long") & (f["close_pos"] >= 0.70))
            | ((f["side"] == "short") & (f["close_pos"] <= 0.30)),
        ),
        spec(
            "weak_close",
            "close_pos",
            lambda f: ((f["side"] == "long") & (f["close_pos"] <= 0.30))
            | ((f["side"] == "short") & (f["close_pos"] >= 0.70)),
        ),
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


def wick_aligned(threshold: float) -> FilterFn:
    def apply(frame: pd.DataFrame) -> pd.Series:
        return ((frame["side"] == "long") & (frame["lower_wick"] >= threshold)) | (
            (frame["side"] == "short") & (frame["upper_wick"] >= threshold)
        )

    return apply


def build_filter_sets(filters: list[dict[str, Any]], max_depth: int) -> list[list[dict[str, Any]]]:
    rows: list[list[dict[str, Any]]] = [[]]
    for depth in range(1, max(0, max_depth) + 1):
        for combo in combinations(filters, depth):
            categories = [item["category"] for item in combo]
            if len(categories) != len(set(categories)):
                continue
            rows.append(list(combo))
    return rows


def apply_filter_set(frame: pd.DataFrame, filters: list[dict[str, Any]]) -> pd.DataFrame:
    subset = frame
    for item in filters:
        subset = subset[item["fn"](subset)]
        if subset.empty:
            break
    return subset.sort_values(["session_date", "entry_index"]).reset_index(drop=True)


def filter_set_name(filters: list[dict[str, Any]]) -> str:
    if not filters:
        return "base"
    return "+".join(item["name"] for item in filters)


def parse_filter_set(value: str) -> list[dict[str, Any]]:
    if value == "base":
        return []
    by_name = {item["name"]: item for item in build_atomic_filters()}
    return [by_name[name] for name in value.split("+") if name in by_name]


def candidate_params(
    base: dict[str, Any],
    filter_name: str,
    filters: list[dict[str, Any]],
    params: dict[str, Any],
    args: argparse.Namespace,
    signal_count: int,
) -> dict[str, Any]:
    filter_key = (
        f"prior_level_scalp|{base['motif']}|{base['side']}|{base['variant']}|{filter_name}|"
        f"target={params['target_points']}|stop={params['stop_points']}|hold={params['max_hold_minutes']}"
    )
    if args.time_cut_minutes > 0:
        filter_key += f"|timecut={args.time_cut_minutes}@{args.time_cut_min_progress_points:g}"
    return {
        "filter_key": filter_key,
        "filter_spec": filter_name,
        "filter_categories": "+".join(item["category"] for item in filters) if filters else "base",
        "motif": base["motif"],
        "variant": base["variant"],
        "side": base["side"],
        "lookback": 1,
        "threshold": 0.0,
        "entry_start_minute": args.entry_start_minute,
        "entry_cutoff_minute": args.entry_cutoff_minute,
        "signal_count": signal_count,
        "target_points": params["target_points"],
        "stop_points": params["stop_points"],
        "max_hold_minutes": params["max_hold_minutes"],
        "target_stop_ratio": params["target_stop_ratio"],
        "time_cut_minutes": args.time_cut_minutes,
        "time_cut_min_progress_points": args.time_cut_min_progress_points,
    }


def prior_level_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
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


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    top = rows[0] if rows else None
    positive_full = next((row for row in rows if row["positive_full_conservative"]), None)
    all_positive = next((row for row in rows if row["positive_all_scenarios"]), None)
    lines = [
        "# MNQ Prior-Level Sweep Scalp Report",
        "",
        "## Conclusion",
        "",
        conclusion(summary, top),
        "",
        "This miner tests RTH prior-session liquidity levels: previous high/low sweep-reclaim, previous high/low breakout impulse, and previous close reclaim/fade. All signals use only the completed prior RTH session and the current signal bar.",
        "",
        "## Summary",
        "",
        f"- Signals: {summary['signals']}",
        f"- Base groups: {summary['base_groups']}",
        f"- Filter sets: {summary['filter_sets']}",
        f"- Bracket params: {summary['bracket_params']}",
        f"- Tested candidates: {summary['tested_candidates']}",
        f"- Path controls: max trades/day={summary['target']['max_trades_per_day']}, realized daily loss limit=${summary['target']['realized_daily_loss_limit']:g}, floating loss cap=${summary['target']['max_daily_floating_loss']:g}",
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
            "This is not a pricing problem; it is a manufacturing problem. Prior-session highs, lows, and closes are visible liquidity references, but the edge must survive delayed entry, no-same-bar replay, and stop-gap fills before it is more than a chart story.",
            "",
            "What can break: the sweep can be real continuation rather than stop-run failure, and the next bar can already be too late. Where hidden convexity lives: the bracket and daily loss stop are stopping-time rules around a crowded reference level.",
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
        return "At least one prior-level scalp survives full-conservative formal replay; it needs visual trade review and wider data before promotion."
    if summary["delay_resilient_passes"] > 0:
        return "At least one prior-level scalp survives the delayed-entry formal gate, but full-conservative replay remains the binding risk."
    if summary["full_conservative_positive_rows"] > 0:
        return "No formal prior-level scalp emerges, but at least one row stays positive under full-conservative all/validation/recent replay."
    if top:
        return "The prior-level sweep scan did not find a deployable 60% scalp under the configured path controls."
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
        f"- {index}. `{row['motif']}|{row['side']}|{row['variant']}|{row['filter_spec']}` "
        f"target={row['target_points']}/stop={row['stop_points']}/hold={row['max_hold_minutes']} "
        f"| formal={row['formal_robust_pass']} delay={row['delay_resilient_pass']} "
        f"full_cons={row['full_conservative_formal_pass']} "
        f"| min_all_avg=${row['min_all_scenario_avg_net_pnl']:.2f} "
        f"full_cons_avg=${float(row['full_conservative_all_avg_net_pnl']):.2f}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
