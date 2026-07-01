from __future__ import annotations

import argparse
import json
import sys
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

from mine_tqqq_limit_regime_filters import aux_asof_lags_nonnegative, merge_aux_features, value_counts  # noqa: E402
from mine_tqqq_scalps import cents_label, round_cent, to_native, validation_split_date  # noqa: E402
from nugget.strategy_research import RTH_START_MINUTE, load_rth_sessions  # noqa: E402


DATA_DIR = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
DEFAULT_DATA = DATA_DIR / "tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_QQQ = DATA_DIR / "qqq_1m_730d_polygon_refresh.csv"
DEFAULT_SPY = DATA_DIR / "spy_1m_730d_polygon_refresh.csv"
DEFAULT_UVXY = DATA_DIR / "uvxy_1m_730d_polygon_refresh.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_strict_event_orders_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export stricter causal TQQQ long-only limit-event orders. "
            "The generated events use only signal-time or earlier RTH bars, then backward as-of auxiliary context."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qqq", type=Path, default=DEFAULT_QQQ)
    parser.add_argument("--spy", type=Path, default=DEFAULT_SPY)
    parser.add_argument("--uvxy", type=Path, default=DEFAULT_UVXY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--entry-start-minute", type=int, default=RTH_START_MINUTE + 5)
    parser.add_argument("--entry-cutoff-minute", type=int, default=15 * 60 + 45)
    parser.add_argument("--offset-cents", default="3,6")
    parser.add_argument("--timeouts", default="1,2")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw_orders = build_strict_orders(sessions, args)
    raw_path = args.out_dir / "tqqq_strict_event_raw_orders.csv"
    raw_orders.to_csv(raw_path, index=False)

    if raw_orders.empty:
        enriched = raw_orders.copy()
    else:
        enriched = merge_aux_features(raw_orders, sessions, args)
    orders_path = args.out_dir / "tqqq_strict_event_orders.csv"
    enriched.to_csv(orders_path, index=False)

    summary = {
        "data": str(args.data),
        "qqq": str(args.qqq),
        "spy": str(args.spy),
        "uvxy": str(args.uvxy),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "raw_orders": int(len(raw_orders)),
        "orders": int(len(enriched)),
        "entry_start_minute": int(args.entry_start_minute),
        "entry_cutoff_minute": int(args.entry_cutoff_minute),
        "offset_cents": parse_int_csv(args.offset_cents),
        "timeouts": parse_int_csv(args.timeouts),
        "motif_counts_raw": value_counts(raw_orders, "motif"),
        "motif_counts": value_counts(enriched, "motif"),
        "side_counts": value_counts(enriched, "side"),
        "variant_count": int(enriched["base_key"].nunique()) if "base_key" in enriched else 0,
        "audit": {
            "tqqq_only_trade_symbol": True,
            "long_only": True,
            "signal_features_known_at_signal_time": True,
            "events_use_only_current_or_prior_rth_bars": True,
            "limit_fill_search_not_run_in_exporter": True,
            "aux_features_backward_asof": True,
            "aux_asof_lags_nonnegative": aux_asof_lags_nonnegative(enriched),
            "daily_best_score_or_quota_used": False,
            "overall_pass": bool(aux_asof_lags_nonnegative(enriched)),
        },
        "outputs": {
            "raw_orders": str(raw_path),
            "orders": str(orders_path),
            "summary_json": str(args.out_dir / "tqqq_strict_event_orders_summary.json"),
            "report": str(args.out_dir / "tqqq_strict_event_orders_report.md"),
        },
    }
    (args.out_dir / "tqqq_strict_event_orders_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "tqqq_strict_event_orders_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_strict_orders(sessions: dict[str, Any], args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    session_dates = sorted(sessions)
    offsets = parse_int_csv(args.offset_cents)
    timeouts = parse_int_csv(args.timeouts)
    for session_pos, session_date in enumerate(session_dates):
        session = sessions[session_date]
        prev_session = sessions[session_dates[session_pos - 1]] if session_pos > 0 else None
        prev_stats = previous_session_stats(prev_session)
        start_index = max(35, first_index_at_or_after_minute(session, int(args.entry_start_minute)))
        for index in range(start_index, len(session)):
            minute = int(session.minute[index])
            if minute >= int(args.entry_cutoff_minute):
                break
            add_opening_range_reclaim_orders(rows, seen, session_date, session, index, offsets, timeouts)
            add_rolling_breakdown_reclaim_orders(rows, seen, session_date, session, index, offsets, timeouts)
            add_vwap_reclaim_orders(rows, seen, session_date, session, index, offsets, timeouts)
            add_volume_exhaustion_reversal_orders(rows, seen, session_date, session, index, offsets, timeouts)
            add_prior_low_reclaim_orders(rows, seen, session_date, session, index, prev_stats, offsets, timeouts)
        if args.progress and (session_pos + 1 == len(session_dates) or (session_pos + 1) % 100 == 0):
            print(f"strict orders session {session_pos + 1}/{len(session_dates)} rows={len(rows)}", flush=True)
    if not rows:
        return empty_orders_frame()
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "base_key", "limit_price"]).reset_index(drop=True)


def add_opening_range_reclaim_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    offsets: list[int],
    timeouts: list[int],
) -> None:
    minute = int(session.minute[index])
    close = float(session.close[index])
    if not bullish_reversal_bar(session, index, close_pos_min=0.65, min_lower_wick=0.06, min_volume_ratio=1.0):
        return
    for opening_minutes in (15, 30):
        range_end_minute = RTH_START_MINUTE + opening_minutes
        if minute <= range_end_minute + 2:
            continue
        range_end_index = first_index_at_or_after_minute(session, range_end_minute)
        if range_end_index <= 3 or index <= range_end_index:
            continue
        range_low = min(float(value) for value in session.low[:range_end_index])
        for break_cents in (0.10, 0.20):
            if recent_min_low(session, index, 3) > range_low - break_cents:
                continue
            for reclaim_cents in (0.00, 0.05):
                if close < range_low + reclaim_cents:
                    continue
                for offset_cents in offsets:
                    for timeout in timeouts:
                        add_order(
                            rows,
                            seen,
                            "or_reclaim_limit",
                            f"or{opening_minutes}_break{cents_label(break_cents)}_reclaim{cents_label(reclaim_cents)}_off{offset_cents:02d}c_to{timeout}",
                            session_date,
                            session,
                            index,
                            close - offset_cents / 100.0,
                            timeout,
                        )


def add_rolling_breakdown_reclaim_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    offsets: list[int],
    timeouts: list[int],
) -> None:
    close = float(session.close[index])
    if not bullish_reversal_bar(session, index, close_pos_min=0.70, min_lower_wick=0.06, min_volume_ratio=1.0):
        return
    for lookback in (10, 20, 30):
        if index <= lookback:
            continue
        prior_low = min(float(value) for value in session.low[index - lookback : index])
        for break_cents in (0.10, 0.20):
            if float(session.low[index]) > prior_low - break_cents:
                continue
            for reclaim_cents in (0.00, 0.05):
                if close < prior_low + reclaim_cents:
                    continue
                for offset_cents in offsets:
                    for timeout in timeouts:
                        add_order(
                            rows,
                            seen,
                            "rolling_breakdown_reclaim_limit",
                            f"lb{lookback}_break{cents_label(break_cents)}_reclaim{cents_label(reclaim_cents)}_off{offset_cents:02d}c_to{timeout}",
                            session_date,
                            session,
                            index,
                            close - offset_cents / 100.0,
                            timeout,
                        )


def add_vwap_reclaim_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    offsets: list[int],
    timeouts: list[int],
) -> None:
    close = float(session.close[index])
    vwap = float(session.vwap[index])
    previous_close = float(session.close[index - 1]) if index > 0 else close
    previous_vwap = float(session.vwap[index - 1]) if index > 0 else vwap
    if not bullish_reversal_bar(session, index, close_pos_min=0.65, min_lower_wick=0.03, min_volume_ratio=0.8):
        return
    for lookback in (3, 5):
        low_vs_vwap = min(float(session.low[item]) - float(session.vwap[item]) for item in range(max(0, index - lookback + 1), index + 1))
        for excursion_cents in (0.15, 0.25, 0.40):
            if low_vs_vwap > -excursion_cents:
                continue
            for reclaim_cents in (0.00, 0.03):
                crossed = previous_close <= previous_vwap - 0.01 and close >= vwap + reclaim_cents
                reclaimed_after_excursion = close >= vwap + reclaim_cents and float(session.low[index]) <= vwap - 0.03
                if not (crossed or reclaimed_after_excursion):
                    continue
                for offset_cents in offsets:
                    for timeout in timeouts:
                        add_order(
                            rows,
                            seen,
                            "vwap_reclaim_limit",
                            f"lb{lookback}_exc{cents_label(excursion_cents)}_reclaim{cents_label(reclaim_cents)}_off{offset_cents:02d}c_to{timeout}",
                            session_date,
                            session,
                            index,
                            close - offset_cents / 100.0,
                            timeout,
                        )


def add_volume_exhaustion_reversal_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    offsets: list[int],
    timeouts: list[int],
) -> None:
    close = float(session.close[index])
    if not bullish_reversal_bar(session, index, close_pos_min=0.75, min_lower_wick=0.08, min_volume_ratio=1.2):
        return
    for lookback in (3, 5, 10):
        if index < lookback:
            continue
        move = (close - float(session.close[index - lookback])) / max(float(session.close[index - lookback]), 1e-9)
        for move_bps in (30, 50, 80):
            if move > -move_bps / 10000.0:
                continue
            for min_vol in (1.2, 1.8):
                if float(session.volume_ratio_20[index]) < min_vol:
                    continue
                for offset_cents in offsets:
                    for timeout in timeouts:
                        add_order(
                            rows,
                            seen,
                            "volume_exhaustion_reversal_limit",
                            f"lb{lookback}_drop{move_bps}bp_vol{int(min_vol * 10):02d}_off{offset_cents:02d}c_to{timeout}",
                            session_date,
                            session,
                            index,
                            close - offset_cents / 100.0,
                            timeout,
                        )


def add_prior_low_reclaim_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    prev_stats: dict[str, float] | None,
    offsets: list[int],
    timeouts: list[int],
) -> None:
    if prev_stats is None:
        return
    close = float(session.close[index])
    prev_low = prev_stats["low"]
    if not bullish_reversal_bar(session, index, close_pos_min=0.65, min_lower_wick=0.06, min_volume_ratio=0.8):
        return
    for sweep_lookback in (1, 3):
        for break_cents in (0.10, 0.20):
            if recent_min_low(session, index, sweep_lookback) > prev_low - break_cents:
                continue
            for reclaim_cents in (0.00, 0.05):
                if close < prev_low + reclaim_cents:
                    continue
                for offset_cents in offsets:
                    for timeout in timeouts:
                        add_order(
                            rows,
                            seen,
                            "prior_low_reclaim_limit",
                            f"sw{sweep_lookback}_break{cents_label(break_cents)}_reclaim{cents_label(reclaim_cents)}_off{offset_cents:02d}c_to{timeout}",
                            session_date,
                            session,
                            index,
                            close - offset_cents / 100.0,
                            timeout,
                        )


def bullish_reversal_bar(
    session: Any,
    index: int,
    *,
    close_pos_min: float,
    min_lower_wick: float,
    min_volume_ratio: float,
) -> bool:
    open_ = float(session.open[index])
    high = float(session.high[index])
    low = float(session.low[index])
    close = float(session.close[index])
    if close < open_:
        return False
    if bar_close_pos(high, low, close) < close_pos_min:
        return False
    lower_wick = max(0.0, min(open_, close) - low)
    if lower_wick < min_lower_wick:
        return False
    if float(session.volume_ratio_20[index]) < min_volume_ratio:
        return False
    return True


def add_order(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    motif: str,
    variant: str,
    session_date: str,
    session: Any,
    signal_index: int,
    limit_price: float,
    timeout: int,
) -> None:
    close = float(session.close[signal_index])
    limit_price = round_cent(limit_price)
    key = (motif, variant, session_date, signal_index, limit_price)
    if key in seen:
        return
    seen.add(key)
    rows.append(
        {
            "session_date": session_date,
            "signal_index": int(signal_index),
            "signal_time": session.timestamp[signal_index],
            "minute": int(session.minute[signal_index]),
            "motif": motif,
            "side": "long",
            "variant": variant,
            "base_key": f"{motif}|long|{variant}",
            "limit_price": limit_price,
            "entry_timeout_bars": int(timeout),
            "close": close,
            "vwap_distance_pct": (close - float(session.vwap[signal_index])) / max(close, 1e-9),
            "ema_diff_pct": (float(session.ema[9][signal_index]) - float(session.ema[21][signal_index]))
            / max(close, 1e-9),
            "volume_ratio": float(session.volume_ratio_20[signal_index]),
            "prev_15_move_pct": previous_move_pct(session, signal_index, 15),
            "range_pos_30": rolling_range_pos(session, signal_index, 30),
            "distance_from_day_high_pct": (max(float(value) for value in session.high[: signal_index + 1]) - close)
            / max(close, 1e-9),
            "distance_from_day_low_pct": (close - min(float(value) for value in session.low[: signal_index + 1]))
            / max(close, 1e-9),
            "limit_distance_from_signal_close_cents": round(abs(close - limit_price) * 100.0, 6),
        }
    )


def previous_session_stats(prev_session: Any | None) -> dict[str, float] | None:
    if prev_session is None:
        return None
    return {
        "high": max(float(value) for value in prev_session.high),
        "low": min(float(value) for value in prev_session.low),
        "close": float(prev_session.close[-1]),
    }


def previous_move_pct(session: Any, index: int, lookback: int) -> float:
    if index < lookback:
        return 0.0
    previous = float(session.close[index - lookback])
    return (float(session.close[index]) - previous) / max(previous, 1e-9)


def rolling_range_pos(session: Any, index: int, lookback: int) -> float:
    start = max(0, index - lookback + 1)
    high = max(float(value) for value in session.high[start : index + 1])
    low = min(float(value) for value in session.low[start : index + 1])
    return bar_close_pos(high, low, float(session.close[index]))


def recent_min_low(session: Any, index: int, lookback: int) -> float:
    start = max(0, index - lookback + 1)
    return min(float(value) for value in session.low[start : index + 1])


def bar_close_pos(high: float, low: float, close: float) -> float:
    span = high - low
    if span <= 0:
        return 0.5
    return (close - low) / span


def first_index_at_or_after_minute(session: Any, minute: int) -> int:
    for index, value in enumerate(session.minute):
        if int(value) >= minute:
            return index
    return len(session)


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in str(value or "").split(",") if item.strip()]


def empty_orders_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "session_date",
            "signal_index",
            "signal_time",
            "minute",
            "motif",
            "side",
            "variant",
            "base_key",
            "limit_price",
            "entry_timeout_bars",
            "close",
            "vwap_distance_pct",
            "ema_diff_pct",
            "volume_ratio",
            "prev_15_move_pct",
            "range_pos_30",
            "distance_from_day_high_pct",
            "distance_from_day_low_pct",
            "limit_distance_from_signal_close_cents",
        ]
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Strict Event Orders",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- raw orders: {summary['raw_orders']}",
        f"- enriched orders: {summary['orders']}",
        f"- motif counts: `{summary['motif_counts']}`",
        f"- variant count: {summary['variant_count']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## No-Leak Rule",
        "",
        "Orders are generated only from current and prior RTH bars at signal time. Auxiliary QQQ/SPY/UVXY features are backward as-of merged with nonnegative lag. This exporter does not run fills, PnL, threshold selection, daily best-score selection, or quota.",
        "",
        "## Files",
        "",
        f"- raw orders: `{summary['outputs']['raw_orders']}`",
        f"- enriched orders: `{summary['outputs']['orders']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
