from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.strategy_research import (  # noqa: E402
    COMMISSION_PER_SIDE,
    ENTRY_CUTOFF_MINUTE,
    POINT_VALUE,
    RTH_START_MINUTE,
    Trade,
    apply_daily_floating_loss_cap,
    first_hour_move,
    fixed_horizon_exit_index,
    load_rth_sessions,
    opening_range_width,
    summarize_trades,
    write_trades_csv,
)


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_motif_miner"
ROUND_TRIP_COMMISSION = COMMISSION_PER_SIDE * 2
SPLIT_AT = "2026-01-01"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine broader MNQ 1m scalp motifs.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-all-trades", type=int, default=300)
    parser.add_argument("--min-validation-trades", type=int, default=80)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--top-reeval", type=int, default=500)
    parser.add_argument("--reuse-events", action="store_true")
    parser.add_argument("--reuse-raw", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    events_path = args.out_dir / "mnq_scalp_motif_events.csv"
    if args.reuse_events and events_path.exists():
        events = pd.read_csv(events_path)
    else:
        events = build_events(sessions)
        events.to_csv(events_path, index=False)

    raw_path = args.out_dir / "mnq_scalp_motif_raw_candidates.csv"
    if args.reuse_raw and raw_path.exists():
        raw_rows = pd.read_csv(raw_path).to_dict("records")
    else:
        raw_rows = search_raw_filters(events, split_date)
        raw_rows.sort(
            key=lambda row: (
                row["raw_all_trades"] >= args.min_all_trades,
                row["raw_validation_trades"] >= args.min_validation_trades,
                row["raw_all_win_rate"],
                row["raw_validation_win_rate"],
                row["raw_all_avg_net_pnl"],
                row["raw_recent_total_net_pnl"],
            ),
            reverse=True,
        )
        write_rows(raw_path, raw_rows)

    reevaluated = []
    for row in select_for_reevaluation(raw_rows, args.top_reeval):
        trades = reevaluate_with_trade_path(events, sessions, row, args.max_daily_floating_loss)
        metrics_all = summarize_trades(trades)
        validation_trades = [trade for trade in trades if trade.session_date >= split_date]
        recent_trades = [
            trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start
        ]
        metrics_validation = summarize_trades(validation_trades)
        metrics_recent = summarize_trades(recent_trades)
        daily = daily_pnl(trades)
        recent_daily = daily_pnl(recent_trades)
        reevaluated.append(
            {
                **row,
                "path_all_trades": metrics_all["trades"],
                "path_all_win_rate": metrics_all["win_rate"],
                "path_all_avg_net_pnl": metrics_all["avg_net_pnl"],
                "path_all_total_net_pnl": metrics_all["total_net_pnl"],
                "path_all_profit_factor": metrics_all["profit_factor"],
                "path_all_max_drawdown": metrics_all["max_drawdown"],
                "path_validation_trades": metrics_validation["trades"],
                "path_validation_win_rate": metrics_validation["win_rate"],
                "path_validation_avg_net_pnl": metrics_validation["avg_net_pnl"],
                "path_validation_total_net_pnl": metrics_validation["total_net_pnl"],
                "path_recent_trades": metrics_recent["trades"],
                "path_recent_win_rate": metrics_recent["win_rate"],
                "path_recent_avg_net_pnl": metrics_recent["avg_net_pnl"],
                "path_recent_total_net_pnl": metrics_recent["total_net_pnl"],
                "positive_days": sum(1 for value in daily.values() if value > 0),
                "negative_days": sum(1 for value in daily.values() if value < 0),
                "largest_positive_day": round(max([0.0, *daily.values()]), 2),
                "worst_day": round(min([0.0, *daily.values()]), 2),
                "max_day_contribution": round(positive_day_contribution(daily), 4),
                "recent_positive_days": sum(1 for value in recent_daily.values() if value > 0),
                "recent_negative_days": sum(1 for value in recent_daily.values() if value < 0),
                "recent_largest_positive_day": round(max([0.0, *recent_daily.values()]), 2),
                "recent_worst_day": round(min([0.0, *recent_daily.values()]), 2),
                "recent_max_day_contribution": round(positive_day_contribution(recent_daily), 4),
                "path_passes_target": (
                    metrics_all["trades"] >= args.min_all_trades
                    and metrics_validation["trades"] >= args.min_validation_trades
                    and metrics_all["win_rate"] >= args.target_win_rate
                    and metrics_all["avg_net_pnl"] >= args.target_avg_net_pnl
                    and metrics_validation["win_rate"] >= args.target_win_rate
                    and metrics_validation["avg_net_pnl"] >= args.target_avg_net_pnl
                ),
            }
        )

    reevaluated.sort(key=path_sort_key, reverse=True)
    path_candidates_path = args.out_dir / "mnq_scalp_motif_path_candidates.csv"
    write_rows(path_candidates_path, reevaluated)

    best_trades_path = args.out_dir / "mnq_scalp_motif_best_trades.csv"
    if reevaluated:
        best_trades = reevaluate_with_trade_path(
            events,
            sessions,
            reevaluated[0],
            args.max_daily_floating_loss,
        )
        write_trades_csv(best_trades_path, best_trades)

    summary = {
        "data": str(args.data),
        "sessions": len(sessions),
        "split_date": split_date,
        "events": len(events),
        "raw_candidates": len(raw_rows),
        "reevaluated_candidates": len(reevaluated),
        "path_passes": sum(1 for row in reevaluated if row["path_passes_target"]),
        "target": {
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_avg_net_pnl": args.target_avg_net_pnl,
            "max_daily_floating_loss": args.max_daily_floating_loss,
            "round_trip_commission": ROUND_TRIP_COMMISSION,
        },
        "output_files": {
            "events": str(events_path),
            "raw_candidates": str(raw_path),
            "path_candidates": str(path_candidates_path),
            "best_trades": str(best_trades_path),
            "report": str(args.out_dir / "mnq_scalp_motif_miner_report.md"),
        },
        "top_path_candidates": reevaluated[:20],
    }
    summary_path = args.out_dir / "mnq_scalp_motif_miner_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_dir / "mnq_scalp_motif_miner_report.md", summary, reevaluated)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_events(sessions: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for session_date, session in sessions.items():
        session_or_30 = opening_range_width(session, 30)
        session_first_hour_move = first_hour_move(session)
        for index in range(35, len(session) - 2):
            minute = int(session.minute[index])
            if minute < RTH_START_MINUTE + 20 or minute >= ENTRY_CUTOFF_MINUTE:
                continue
            rows.extend(build_sweep_reclaim_events(session_date, session, index, session_or_30, session_first_hour_move))
            rows.extend(build_vwap_bounce_events(session_date, session, index, session_or_30, session_first_hour_move))
            rows.extend(build_or_edge_failure_events(session_date, session, index, session_or_30, session_first_hour_move))
            rows.extend(build_drive_pullback_events(session_date, session, index, session_or_30, session_first_hour_move))
            rows.extend(build_micro_continuation_events(session_date, session, index, session_or_30, session_first_hour_move))
    return pd.DataFrame(rows)


def build_sweep_reclaim_events(
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> list[dict[str, Any]]:
    rows = []
    for lookback, sweep_points, hold_minutes in product((5, 10, 20), (2.0, 4.0, 8.0, 12.0), (1, 2, 3, 5)):
        if index < lookback:
            continue
        prior_high = float(max(session.high[index - lookback : index]))
        prior_low = float(min(session.low[index - lookback : index]))
        current_open = float(session.open[index])
        current_close = float(session.close[index])
        lower_sweep = float(session.low[index]) <= prior_low - sweep_points
        upper_sweep = float(session.high[index]) >= prior_high + sweep_points
        if lower_sweep and current_close > prior_low and current_close >= current_open:
            rows.append(make_event("sweep_reclaim", "long", session_date, session, index, hold_minutes, lookback, sweep_points, opening_range_30, first_hour))
        if upper_sweep and current_close < prior_high and current_close <= current_open:
            rows.append(make_event("sweep_reclaim", "short", session_date, session, index, hold_minutes, lookback, sweep_points, opening_range_30, first_hour))
    return [row for row in rows if row]


def build_vwap_bounce_events(
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> list[dict[str, Any]]:
    rows = []
    vwap = float(session.vwap[index])
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    ema_fast = float(session.ema[9][index])
    ema_slow = float(session.ema[21][index])
    for excursion, hold_minutes in product((8.0, 12.0, 16.0, 24.0, 32.0), (1, 2, 3, 5)):
        if float(session.low[index]) <= vwap - excursion and current_close >= vwap and current_close >= current_open:
            rows.append(make_event("vwap_bounce", "long", session_date, session, index, hold_minutes, 0, excursion, opening_range_30, first_hour))
        if float(session.high[index]) >= vwap + excursion and current_close <= vwap and current_close <= current_open:
            rows.append(make_event("vwap_bounce", "short", session_date, session, index, hold_minutes, 0, excursion, opening_range_30, first_hour))
        if (
            float(session.low[index]) <= vwap - excursion
            and current_close >= ema_fast
            and ema_fast >= ema_slow
            and current_close >= current_open
        ):
            rows.append(make_event("ema_reclaim_after_vwap", "long", session_date, session, index, hold_minutes, 0, excursion, opening_range_30, first_hour))
        if (
            float(session.high[index]) >= vwap + excursion
            and current_close <= ema_fast
            and ema_fast <= ema_slow
            and current_close <= current_open
        ):
            rows.append(make_event("ema_reclaim_after_vwap", "short", session_date, session, index, hold_minutes, 0, excursion, opening_range_30, first_hour))
    return [row for row in rows if row]


def build_or_edge_failure_events(
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> list[dict[str, Any]]:
    rows = []
    or_indices = [i for i, minute in enumerate(session.minute) if RTH_START_MINUTE <= int(minute) < RTH_START_MINUTE + 30]
    if not or_indices:
        return rows
    or_high = float(max(session.high[min(or_indices) : max(or_indices) + 1]))
    or_low = float(min(session.low[min(or_indices) : max(or_indices) + 1]))
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    for buffer_points, hold_minutes in product((0.0, 2.0, 4.0, 8.0), (1, 2, 3, 5)):
        if float(session.low[index]) <= or_low - buffer_points and current_close > or_low and current_close >= current_open:
            rows.append(make_event("or_edge_failure", "long", session_date, session, index, hold_minutes, 30, buffer_points, opening_range_30, first_hour))
        if float(session.high[index]) >= or_high + buffer_points and current_close < or_high and current_close <= current_open:
            rows.append(make_event("or_edge_failure", "short", session_date, session, index, hold_minutes, 30, buffer_points, opening_range_30, first_hour))
    return [row for row in rows if row]


def build_drive_pullback_events(
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> list[dict[str, Any]]:
    rows = []
    if index < 20:
        return rows
    vwap = float(session.vwap[index])
    close = float(session.close[index])
    ema_fast = float(session.ema[9][index])
    ema_slow = float(session.ema[21][index])
    for drive_lookback, drive_points, hold_minutes in product((10, 20, 30), (24.0, 36.0, 48.0, 64.0), (1, 2, 3, 5)):
        if index < drive_lookback:
            continue
        drive = close - float(session.close[index - drive_lookback])
        prior_pullback = min(float(session.low[i]) - float(session.ema[9][i]) for i in range(max(0, index - 5), index + 1))
        prior_pop = max(float(session.high[i]) - float(session.ema[9][i]) for i in range(max(0, index - 5), index + 1))
        if drive >= drive_points and prior_pullback <= -4.0 and close >= ema_fast >= ema_slow and close >= vwap:
            rows.append(make_event("drive_pullback_continuation", "long", session_date, session, index, hold_minutes, drive_lookback, drive_points, opening_range_30, first_hour))
        if drive <= -drive_points and prior_pop >= 4.0 and close <= ema_fast <= ema_slow and close <= vwap:
            rows.append(make_event("drive_pullback_continuation", "short", session_date, session, index, hold_minutes, drive_lookback, drive_points, opening_range_30, first_hour))
    return [row for row in rows if row]


def build_micro_continuation_events(
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> list[dict[str, Any]]:
    rows = []
    close = float(session.close[index])
    current_open = float(session.open[index])
    volume_ratio = safe_value(session.volume_ratio_20, index)
    for lookback, threshold, hold_minutes in product((1, 2, 3), (12.0, 16.0, 24.0, 32.0), (1, 2, 3)):
        if index < lookback:
            continue
        momentum = close - float(session.close[index - lookback])
        if momentum >= threshold and close >= current_open and volume_ratio >= 1.2:
            rows.append(make_event("micro_continuation", "long", session_date, session, index, hold_minutes, lookback, threshold, opening_range_30, first_hour))
        if momentum <= -threshold and close <= current_open and volume_ratio >= 1.2:
            rows.append(make_event("micro_continuation", "short", session_date, session, index, hold_minutes, lookback, threshold, opening_range_30, first_hour))
    return [row for row in rows if row]


def make_event(
    motif: str,
    side: str,
    session_date: str,
    session: Any,
    signal_index: int,
    hold_minutes: int,
    lookback: int,
    threshold: float,
    opening_range_30: float,
    first_hour: float,
) -> dict[str, Any] | None:
    entry_index = signal_index + 1
    exit_index = fixed_horizon_exit_index(session, entry_index, hold_minutes)
    if exit_index is None:
        return None
    entry = float(session.open[entry_index])
    exit_price = float(session.close[exit_index])
    signed_points = exit_price - entry if side == "long" else entry - exit_price
    gross = signed_points * POINT_VALUE
    net = gross - ROUND_TRIP_COMMISSION
    close = float(session.close[signal_index])
    vwap = float(session.vwap[signal_index])
    return {
        "motif": motif,
        "side": side,
        "session_date": session_date,
        "signal_time": session.timestamp[signal_index],
        "entry_time": session.timestamp[entry_index],
        "exit_time": session.timestamp[exit_index],
        "signal_index": signal_index,
        "entry_index": entry_index,
        "exit_index": exit_index,
        "minute": int(session.minute[signal_index]),
        "hold_minutes": hold_minutes,
        "lookback": lookback,
        "threshold": threshold,
        "entry": entry,
        "exit": exit_price,
        "points": round(signed_points, 10),
        "gross_pnl": round(gross, 10),
        "net_pnl": round(net, 10),
        "win": net > 0,
        "body": safe_value(session.body, signal_index),
        "lower_wick": safe_value(session.lower_wick, signal_index),
        "upper_wick": safe_value(session.upper_wick, signal_index),
        "volume_ratio": safe_value(session.volume_ratio_20, signal_index),
        "vwap_distance": close - vwap,
        "vwap_excursion": abs(close - vwap),
        "close_ge_vwap": close >= vwap,
        "ema_diff": float(session.ema[9][signal_index] - session.ema[21][signal_index]),
        "ema_up": float(session.ema[9][signal_index]) >= float(session.ema[21][signal_index]),
        "green_bar": close >= float(session.open[signal_index]),
        "opening_range_30": opening_range_30,
        "first_hour_move": first_hour,
        "prev_10_move": previous_move(session, signal_index, 10),
        "prev_30_move": previous_move(session, signal_index, 30),
    }


def search_raw_filters(events: pd.DataFrame, split_date: str) -> list[dict[str, Any]]:
    if events.empty:
        return []
    rows: list[dict[str, Any]] = []
    recent_start = date.fromisoformat(str(events["session_date"].max())) - timedelta(days=30)
    recent_start_text = recent_start.isoformat()
    event_params = (
        events[["motif", "hold_minutes", "lookback", "threshold"]]
        .drop_duplicates()
        .sort_values(["motif", "hold_minutes", "lookback", "threshold"])
    )
    for _, params in event_params.iterrows():
        motif = str(params["motif"])
        hold_minutes = int(params["hold_minutes"])
        lookback = int(params["lookback"])
        threshold = float(params["threshold"])
        base = events[
            (events["motif"] == motif)
            & (events["hold_minutes"] == hold_minutes)
            & (events["lookback"] == lookback)
            & (events["threshold"] == threshold)
        ]
        if base.empty:
            continue
        for side in ("long", "short", "both"):
            side_base = base
            if side != "both":
                side_base = side_base[side_base["side"] == side]
            if side_base.empty:
                continue
            append_raw_rows_for_base(
                rows,
                events,
                side_base,
                split_date,
                recent_start_text,
                motif,
                side,
                hold_minutes,
                lookback,
                threshold,
            )
    return rows


def append_raw_rows_for_base(
    rows: list[dict[str, Any]],
    events: pd.DataFrame,
    base: pd.DataFrame,
    split_date: str,
    recent_start_text: str,
    motif: str,
    side: str,
    hold_minutes: int,
    lookback: int,
    threshold: float,
) -> None:
    for window_name, start_minute, cutoff_minute in windows():
        window = base[(base["minute"] >= start_minute) & (base["minute"] < cutoff_minute)]
        if window.empty:
            continue
        for feature_name, min_volume_ratio, min_opening_range, max_abs_first_hour, require_trend_align, require_vwap_align in feature_specs():
            subset = apply_feature_filter(
                window,
                min_volume_ratio=min_volume_ratio,
                min_opening_range=min_opening_range,
                max_abs_first_hour=max_abs_first_hour,
                require_trend_align=require_trend_align,
                require_vwap_align=require_vwap_align,
            )
            metrics_all = frame_metrics(subset)
            if metrics_all["trades"] < 20:
                continue
            validation = subset[subset["session_date"] >= split_date]
            recent = subset[subset["session_date"] >= recent_start_text]
            metrics_validation = frame_metrics(validation)
            metrics_recent = frame_metrics(recent)
            rows.append(
                {
                    "motif": motif,
                    "side": side,
                    "hold_minutes": hold_minutes,
                    "lookback": lookback,
                    "threshold": threshold,
                    "feature_name": feature_name,
                    "window_name": window_name,
                    "entry_start_minute": start_minute,
                    "entry_cutoff_minute": cutoff_minute,
                    "min_volume_ratio": min_volume_ratio,
                    "min_opening_range": min_opening_range,
                    "max_abs_first_hour": max_abs_first_hour,
                    "require_trend_align": require_trend_align,
                    "require_vwap_align": require_vwap_align,
                    "raw_all_trades": metrics_all["trades"],
                    "raw_all_win_rate": metrics_all["win_rate"],
                    "raw_all_avg_net_pnl": metrics_all["avg_net_pnl"],
                    "raw_all_total_net_pnl": metrics_all["total_net_pnl"],
                    "raw_validation_trades": metrics_validation["trades"],
                    "raw_validation_win_rate": metrics_validation["win_rate"],
                    "raw_validation_avg_net_pnl": metrics_validation["avg_net_pnl"],
                    "raw_validation_total_net_pnl": metrics_validation["total_net_pnl"],
                    "raw_recent_trades": metrics_recent["trades"],
                    "raw_recent_win_rate": metrics_recent["win_rate"],
                    "raw_recent_total_net_pnl": metrics_recent["total_net_pnl"],
                    "filter_key": filter_key(
                        motif,
                        side,
                        hold_minutes,
                        lookback,
                        threshold,
                        feature_name,
                        window_name,
                        min_volume_ratio,
                        min_opening_range,
                        max_abs_first_hour,
                        require_trend_align,
                        require_vwap_align,
                    ),
                }
            )


def reevaluate_with_trade_path(
    events: pd.DataFrame,
    sessions: dict[str, Any],
    row: dict[str, Any],
    max_daily_floating_loss: float,
) -> list[Trade]:
    selected = apply_row_filter(events, row)
    trades: list[Trade] = []
    for session_date, group in selected.groupby("session_date", sort=True):
        session_trades: list[Trade] = []
        last_exit_index = -1
        daily_count = 0
        group = group.sort_values(["entry_index", "exit_index"])
        for _, event in group.iterrows():
            if int(event["entry_index"]) <= last_exit_index:
                continue
            if daily_count >= 30:
                break
            trade = event_to_trade(event, row["filter_key"])
            session_trades.append(trade)
            last_exit_index = trade.exit_index
            daily_count += 1
        if max_daily_floating_loss > 0.0 and session_trades:
            session_trades = apply_daily_floating_loss_cap(
                sessions[session_date],
                session_trades,
                max_daily_floating_loss,
            )
        trades.extend(session_trades)
    return sorted(trades, key=lambda trade: (trade.session_date, trade.entry_index, trade.exit_index))


def event_to_trade(event: pd.Series, strategy_key: str) -> Trade:
    return Trade(
        strategy_key=strategy_key,
        family=f"scalp_motif_{event['motif']}",
        session_date=str(event["session_date"]),
        entry_index=int(event["entry_index"]),
        exit_index=int(event["exit_index"]),
        side=str(event["side"]),
        entry_time=str(event["entry_time"]),
        exit_time=str(event["exit_time"]),
        entry=float(event["entry"]),
        exit=float(event["exit"]),
        stop=float(event["entry"]),
        target=float(event["entry"]),
        points=round(float(event["points"]), 10),
        gross_pnl=round(float(event["gross_pnl"]), 10),
        commission=ROUND_TRIP_COMMISSION,
        net_pnl=round(float(event["net_pnl"]), 10),
        outcome="fixed_horizon",
        hold_minutes=int(event["hold_minutes"]),
    )


def apply_row_filter(events: pd.DataFrame, row: dict[str, Any]) -> pd.DataFrame:
    subset = events[
        (events["motif"] == row["motif"])
        & (events["hold_minutes"] == int(row["hold_minutes"]))
        & (events["lookback"] == int(row["lookback"]))
        & (events["threshold"] == float(row["threshold"]))
        & (events["minute"] >= int(row["entry_start_minute"]))
        & (events["minute"] < int(row["entry_cutoff_minute"]))
    ]
    if row["side"] != "both":
        subset = subset[subset["side"] == row["side"]]
    return apply_feature_filter(
        subset,
        min_volume_ratio=float(row["min_volume_ratio"]),
        min_opening_range=float(row["min_opening_range"]),
        max_abs_first_hour=float(row["max_abs_first_hour"]),
        require_trend_align=parse_bool(row["require_trend_align"]),
        require_vwap_align=parse_bool(row["require_vwap_align"]),
    )


def apply_feature_filter(
    frame: pd.DataFrame,
    *,
    min_volume_ratio: float,
    min_opening_range: float,
    max_abs_first_hour: float,
    require_trend_align: bool,
    require_vwap_align: bool,
) -> pd.DataFrame:
    subset = frame[
        (frame["volume_ratio"] >= min_volume_ratio)
        & (frame["opening_range_30"] >= min_opening_range)
        & (frame["first_hour_move"].abs() <= max_abs_first_hour)
    ]
    if require_trend_align:
        long_ok = (subset["side"] == "long") & subset["ema_up"]
        short_ok = (subset["side"] == "short") & ~subset["ema_up"]
        subset = subset[long_ok | short_ok]
    if require_vwap_align:
        long_ok = (subset["side"] == "long") & subset["close_ge_vwap"]
        short_ok = (subset["side"] == "short") & ~subset["close_ge_vwap"]
        subset = subset[long_ok | short_ok]
    return subset


def select_for_reevaluation(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    sort_plans = (
        lambda row: (row["raw_all_trades"] >= 300, row["raw_all_win_rate"], row["raw_all_avg_net_pnl"]),
        lambda row: (row["raw_all_trades"] >= 300, row["raw_all_avg_net_pnl"], row["raw_validation_avg_net_pnl"]),
        lambda row: (row["raw_validation_trades"] >= 80, row["raw_validation_win_rate"], row["raw_validation_avg_net_pnl"]),
        lambda row: (row["raw_recent_total_net_pnl"], row["raw_recent_win_rate"], row["raw_all_avg_net_pnl"]),
        lambda row: (row["raw_all_trades"], row["raw_all_avg_net_pnl"], row["raw_all_win_rate"]),
    )
    for sort_key in sort_plans:
        for row in sorted(rows, key=sort_key, reverse=True)[:limit]:
            selected[row["filter_key"]] = row
    return list(selected.values())[:limit]


def path_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["path_passes_target"],
        row["path_all_trades"] >= 300,
        row["path_validation_trades"] >= 80,
        row["path_all_avg_net_pnl"] > 0,
        row["path_validation_avg_net_pnl"] > 0,
        row["path_validation_win_rate"],
        row["path_all_win_rate"],
        row["path_recent_total_net_pnl"],
        row["path_all_avg_net_pnl"],
    )


def frame_metrics(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_net_pnl": 0.0,
            "total_net_pnl": 0.0,
        }
    total = float(frame["net_pnl"].sum())
    trades = len(frame)
    return {
        "trades": trades,
        "win_rate": round(float(frame["win"].mean()), 4),
        "avg_net_pnl": round(total / trades, 4),
        "total_net_pnl": round(total, 2),
    }


def windows() -> tuple[tuple[str, int, int], ...]:
    return (
        ("morning", 9 * 60 + 50, 11 * 60 + 30),
        ("midday", 10 * 60, 14 * 60),
        ("late_midday", 10 * 60 + 30, 14 * 60),
        ("afternoon", 12 * 60, ENTRY_CUTOFF_MINUTE),
        ("all", 9 * 60 + 50, ENTRY_CUTOFF_MINUTE),
    )


def feature_specs() -> tuple[tuple[str, float, float, float, bool, bool], ...]:
    return (
        ("base", 0.0, 0.0, 999999.0, False, False),
        ("vol12", 1.2, 0.0, 999999.0, False, False),
        ("vol15", 1.5, 0.0, 999999.0, False, False),
        ("or80", 0.0, 80.0, 999999.0, False, False),
        ("calm120", 0.0, 0.0, 120.0, False, False),
        ("trend", 0.0, 0.0, 999999.0, True, False),
        ("vwap", 0.0, 0.0, 999999.0, False, True),
        ("vol12_or80", 1.2, 80.0, 999999.0, False, False),
        ("vol12_trend", 1.2, 0.0, 999999.0, True, False),
        ("or80_calm120", 0.0, 80.0, 120.0, False, False),
    )


def daily_pnl(trades: list[Trade]) -> dict[str, float]:
    values: dict[str, float] = defaultdict(float)
    for trade in trades:
        values[trade.session_date] += trade.net_pnl
    return {key: round(value, 2) for key, value in sorted(values.items())}


def positive_day_contribution(daily: dict[str, float]) -> float:
    total = sum(daily.values())
    if total <= 0:
        return 1.0
    positive_values = [value for value in daily.values() if value > 0]
    if not positive_values:
        return 1.0
    return max(positive_values) / total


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


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def split_sessions_by_date(sessions: dict[str, Any], *, split_at: str) -> str:
    dates = sorted(sessions)
    if any(session_date >= split_at for session_date in dates) and any(
        session_date < split_at for session_date in dates
    ):
        return split_at
    return dates[int(len(dates) * 0.7)]


def filter_key(*values: Any) -> str:
    return "|".join(str(value) for value in values)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    top_300 = [row for row in rows if row["path_all_trades"] >= summary["target"]["min_all_trades"]][:12]
    passes = [row for row in rows if row["path_passes_target"]][:12]
    high_freq_positive = [
        row
        for row in rows
        if row["path_all_trades"] >= 500
        and row["path_all_avg_net_pnl"] > 0
        and row["path_validation_avg_net_pnl"] > 0
    ][:12]
    lines = [
        "# MNQ Scalp Motif Miner Report",
        "",
        "## Conclusion",
        "",
        conclusion_line(summary, rows),
        "",
        "This branch tests broader scalp motifs rather than another copy of the same threshold grid: sweep reclaim, VWAP bounce, opening-range edge failure, drive pullback continuation, and high-volume micro continuation.",
        "",
        "## Summary",
        "",
        f"- Sessions: {summary['sessions']}",
        f"- Extracted motif event rows: {summary['events']}",
        f"- Raw filter candidates: {summary['raw_candidates']}",
        f"- Path-evaluated candidates: {summary['reevaluated_candidates']}",
        f"- Full target passes: {summary['path_passes']}",
        f"- Round-trip commission: `${summary['target']['round_trip_commission']:.2f}`",
        f"- Max daily floating-loss barrier: `${summary['target']['max_daily_floating_loss']:.2f}`",
        "",
        "## Full Target Passes",
        "",
    ]
    lines.extend(format_rows(passes))
    lines.extend(["", "## Best 300+ Trade Rows", ""])
    lines.extend(format_rows(top_300))
    lines.extend(["", "## High-Frequency Positive Rows", ""])
    lines.extend(format_rows(high_freq_positive))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is still a manufacturing problem. These are behavioral 1-minute motifs, not deterministic spread-capture edges. The daily loss cap is a path-dependent barrier; the trade list can look better because the cap truncates bad intraday paths, but that truncation must be executable in real time.",
            "",
            "The hidden convexity is the stop-like daily barrier and the event clustering after fast moves. If liquidity or fill quality worsens exactly when the motif fires, the realized distribution can be worse than the OHLCV path suggests.",
            "",
            "## Artifacts",
            "",
            f"- Events: `{summary['output_files']['events']}`",
            f"- Raw candidates: `{summary['output_files']['raw_candidates']}`",
            f"- Path candidates: `{summary['output_files']['path_candidates']}`",
            f"- Best trades: `{summary['output_files']['best_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion_line(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    if summary["path_passes"]:
        best = next(row for row in rows if row["path_passes_target"])
        return (
            "A broader scalp motif candidate passed the strict target in this research branch: "
            f"{best['motif']} {best['side']} with {best['path_all_trades']} trades, "
            f"{best['path_all_win_rate']:.2%} full-sample win rate, and "
            f"{best['path_validation_win_rate']:.2%} validation win rate."
        )
    return (
        "No broader scalp motif passed the strict 60% full-sample and validation win-rate target "
        "with 300+ full-sample trades, 80+ validation trades, positive expectancy, commission, "
        "non-overlap, and the daily floating-loss barrier."
    )


def format_rows(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["- None"]
    lines = []
    for index, row in enumerate(rows, start=1):
        lines.append(
            "- "
            f"{index}. {row['motif']} {row['side']} {row['window_name']} {row['feature_name']} "
            f"hold={row['hold_minutes']}m lookback={row['lookback']} threshold={row['threshold']} "
            f"trades={row['path_all_trades']}, "
            f"win={row['path_all_win_rate']:.4f}, "
            f"avg=${row['path_all_avg_net_pnl']:.2f}, "
            f"valid={row['path_validation_trades']}/"
            f"{row['path_validation_win_rate']:.4f}/"
            f"${row['path_validation_avg_net_pnl']:.2f}, "
            f"recent={row['path_recent_trades']}/"
            f"{row['path_recent_win_rate']:.4f}/"
            f"${row['path_recent_total_net_pnl']:.2f}, "
            f"dd=${row['path_all_max_drawdown']:.2f}, "
            f"max_day={row['max_day_contribution']:.4f}, "
            f"filter={row['filter_key']}"
        )
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
