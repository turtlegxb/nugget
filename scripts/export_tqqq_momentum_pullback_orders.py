from __future__ import annotations

import argparse
import json
import math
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
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_momentum_pullback_orders_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export causal TQQQ long-only momentum continuation / pullback-follow-through "
            "limit orders. The exporter does not run fills, PnL, score selection, daily "
            "quota, or daily best-score selection."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qqq", type=Path, default=DEFAULT_QQQ)
    parser.add_argument("--spy", type=Path, default=DEFAULT_SPY)
    parser.add_argument("--uvxy", type=Path, default=DEFAULT_UVXY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--entry-start-minute", type=int, default=RTH_START_MINUTE + 8)
    parser.add_argument("--entry-cutoff-minute", type=int, default=15 * 60 + 45)
    parser.add_argument("--offset-cents", default="3")
    parser.add_argument("--anchor-offset-cents", default="0")
    parser.add_argument("--timeouts", default="1,2")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw_orders = build_momentum_pullback_orders(sessions, args)
    raw_path = args.out_dir / "tqqq_momentum_pullback_raw_orders.csv"
    raw_orders.to_csv(raw_path, index=False)

    if raw_orders.empty:
        enriched = raw_orders.copy()
    else:
        enriched = merge_aux_features(raw_orders, sessions, args)
    orders_path = args.out_dir / "tqqq_momentum_pullback_orders.csv"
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
        "anchor_offset_cents": parse_int_csv(args.anchor_offset_cents),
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
            "summary_json": str(args.out_dir / "tqqq_momentum_pullback_orders_summary.json"),
            "report": str(args.out_dir / "tqqq_momentum_pullback_orders_report.md"),
        },
    }
    (args.out_dir / "tqqq_momentum_pullback_orders_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "tqqq_momentum_pullback_orders_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_momentum_pullback_orders(sessions: dict[str, Any], args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    session_dates = sorted(sessions)
    offsets = parse_int_csv(args.offset_cents)
    anchor_offsets = parse_int_csv(args.anchor_offset_cents)
    timeouts = parse_int_csv(args.timeouts)
    for session_pos, session_date in enumerate(session_dates):
        session = sessions[session_date]
        start_index = first_index_at_or_after_minute(session, int(args.entry_start_minute))
        for index in range(start_index, len(session)):
            minute = int(session.minute[index])
            if minute >= int(args.entry_cutoff_minute):
                break
            add_opening_drive_pullback_orders(
                rows, seen, session_date, session, index, offsets, anchor_offsets, timeouts
            )
            add_trend_ema_pullback_orders(rows, seen, session_date, session, index, offsets, anchor_offsets, timeouts)
            add_breakout_retest_followthrough_orders(
                rows, seen, session_date, session, index, offsets, anchor_offsets, timeouts
            )
            add_vwap_trend_pullback_orders(rows, seen, session_date, session, index, offsets, anchor_offsets, timeouts)
        if args.progress and (session_pos + 1 == len(session_dates) or (session_pos + 1) % 100 == 0):
            print(f"momentum pullback session {session_pos + 1}/{len(session_dates)} rows={len(rows)}", flush=True)
    if not rows:
        return empty_orders_frame()
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "base_key", "limit_price"]).reset_index(
        drop=True
    )


def add_opening_drive_pullback_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    offsets: list[int],
    anchor_offsets: list[int],
    timeouts: list[int],
) -> None:
    if not bullish_followthrough_bar(session, index, close_pos_min=0.62, min_volume_ratio=0.9):
        return
    close = float(session.close[index])
    minute = int(session.minute[index])
    if minute >= 12 * 60:
        return
    for drive_minutes in (15, 30):
        drive_end_minute = RTH_START_MINUTE + drive_minutes
        if minute <= drive_end_minute + 2:
            continue
        drive_end_index = first_index_at_or_after_minute(session, drive_end_minute)
        if drive_end_index <= 2 or index <= drive_end_index:
            continue
        drive_open = float(session.open[0])
        drive_close = float(session.close[drive_end_index - 1])
        drive_high = rolling_high(session, drive_end_index - 1, drive_end_index, include_current=True)
        drive_low = rolling_low(session, drive_end_index - 1, drive_end_index, include_current=True)
        if close < drive_low:
            continue
        if rolling_low_range(session, drive_end_index, index) < drive_low - 0.05:
            continue
        drive_return = pct_change(drive_close, drive_open)
        drive_close_pos = bar_close_pos(drive_high, drive_low, drive_close)
        for min_drive_bps in (70,):
            if drive_return < min_drive_bps / 10000.0:
                continue
            for min_drive_pos in (0.70,):
                if drive_close_pos < min_drive_pos:
                    continue
                anchors = {
                    "vwap": float(session.vwap[index]),
                    "ema9": float(session.ema[9][index]),
                    "drive_high": drive_high,
                }
                for anchor_name, anchor in anchors.items():
                    if anchor_name == "drive_high" and close < anchor:
                        continue
                    if anchor_name == "drive_mid" and close < anchor:
                        continue
                    context = {
                        "drive_minutes": float(drive_minutes),
                        "drive_return_pct": drive_return,
                        "drive_close_pos": drive_close_pos,
                        "breakout_age_bars": math.nan,
                    }
                    add_anchor_pullback_variants(
                        rows,
                        seen,
                        motif="opening_drive_pullback_limit",
                        variant_prefix=(
                            f"od{drive_minutes}_ret{min_drive_bps}bp_"
                            f"pos{int(min_drive_pos * 100):02d}_{anchor_name}"
                        ),
                        session_date=session_date,
                        session=session,
                        index=index,
                        anchor_name=anchor_name,
                        anchor=anchor,
                        offsets=offsets,
                        anchor_offsets=anchor_offsets,
                        timeouts=timeouts,
                        buffers=(0.03, 0.06),
                        reclaims=(0.03,),
                        context=context,
                    )


def add_trend_ema_pullback_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    offsets: list[int],
    anchor_offsets: list[int],
    timeouts: list[int],
) -> None:
    if index < 30:
        return
    if not bullish_followthrough_bar(session, index, close_pos_min=0.62, min_volume_ratio=0.9):
        return
    close = float(session.close[index])
    ema9 = float(session.ema[9][index])
    ema21 = float(session.ema[21][index])
    ema55 = float(session.ema[55][index])
    vwap = float(session.vwap[index])
    if close < vwap:
        return
    if not (ema9 > ema21 > ema55):
        return
    for lookback, min_move_bps in ((15, 45), (30, 70)):
        move = previous_move_pct(session, index, lookback)
        if move < min_move_bps / 10000.0:
            continue
        anchors = {"ema9": ema9, "ema21": ema21}
        for anchor_name, anchor in anchors.items():
            context = {
                "drive_minutes": math.nan,
                "drive_return_pct": math.nan,
                "drive_close_pos": math.nan,
                "breakout_age_bars": math.nan,
                "impulse_lookback": float(lookback),
                "impulse_move_pct": move,
            }
            add_anchor_pullback_variants(
                rows,
                seen,
                motif="trend_ema_pullback_limit",
                variant_prefix=f"ema9_21_55_lb{lookback}_move{min_move_bps}bp_{anchor_name}",
                session_date=session_date,
                session=session,
                index=index,
                anchor_name=anchor_name,
                anchor=anchor,
                offsets=offsets,
                anchor_offsets=anchor_offsets,
                timeouts=timeouts,
                buffers=(0.03, 0.06),
                reclaims=(0.03,),
                context=context,
            )


def add_breakout_retest_followthrough_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    offsets: list[int],
    anchor_offsets: list[int],
    timeouts: list[int],
) -> None:
    if not bullish_followthrough_bar(session, index, close_pos_min=0.65, min_volume_ratio=1.0):
        return
    close = float(session.close[index])
    for lookback in (20, 40, 60):
        if index <= lookback + 2:
            continue
        for age in (1, 2, 3):
            breakout_index = index - age
            if breakout_index <= lookback:
                continue
            prior_high = rolling_high(session, breakout_index - 1, lookback, include_current=True)
            if not is_finite(prior_high):
                continue
            for break_cents in (0.10, 0.20):
                if float(session.close[breakout_index]) < prior_high + break_cents:
                    continue
                if close < prior_high:
                    continue
                context = {
                    "drive_minutes": math.nan,
                    "drive_return_pct": math.nan,
                    "drive_close_pos": math.nan,
                    "breakout_age_bars": float(age),
                    "breakout_lookback": float(lookback),
                    "breakout_level": prior_high,
                    "breakout_close_distance_pct": (float(session.close[breakout_index]) - prior_high)
                    / max(float(session.close[breakout_index]), 1e-9),
                }
                add_anchor_pullback_variants(
                    rows,
                    seen,
                    motif="breakout_retest_followthrough_limit",
                    variant_prefix=f"bo{lookback}_age{age}_break{cents_label(break_cents)}",
                    session_date=session_date,
                    session=session,
                    index=index,
                    anchor_name="breakout_high",
                    anchor=prior_high,
                    offsets=offsets,
                    anchor_offsets=anchor_offsets,
                    timeouts=timeouts,
                    buffers=(0.03, 0.06),
                    reclaims=(0.03,),
                    context=context,
                )


def add_vwap_trend_pullback_orders(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    offsets: list[int],
    anchor_offsets: list[int],
    timeouts: list[int],
) -> None:
    if index < 20:
        return
    if not bullish_followthrough_bar(session, index, close_pos_min=0.62, min_volume_ratio=0.9):
        return
    close = float(session.close[index])
    vwap = float(session.vwap[index])
    if close < vwap:
        return
    session_move = pct_change(close, float(session.open[0]))
    if session_move < 0.005:
        return
    if float(session.ema[9][index]) < float(session.ema[21][index]):
        return
    for lookback in (20,):
        if fraction_above_vwap(session, index, lookback) < 0.80:
            continue
        for min_session_move_bps in (50,):
            if session_move < min_session_move_bps / 10000.0:
                continue
            context = {
                "drive_minutes": math.nan,
                "drive_return_pct": math.nan,
                "drive_close_pos": math.nan,
                "breakout_age_bars": math.nan,
                "impulse_lookback": float(lookback),
                "impulse_move_pct": previous_move_pct(session, index, lookback),
            }
            add_anchor_pullback_variants(
                rows,
                seen,
                motif="vwap_trend_pullback_limit",
                variant_prefix=f"abovevwap{lookback}_sess{min_session_move_bps}bp",
                session_date=session_date,
                session=session,
                index=index,
                anchor_name="vwap",
                anchor=vwap,
                offsets=offsets,
                anchor_offsets=anchor_offsets,
                timeouts=timeouts,
                buffers=(0.03, 0.06),
                reclaims=(0.03,),
                context=context,
            )


def add_anchor_pullback_variants(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    *,
    motif: str,
    variant_prefix: str,
    session_date: str,
    session: Any,
    index: int,
    anchor_name: str,
    anchor: float,
    offsets: list[int],
    anchor_offsets: list[int],
    timeouts: list[int],
    buffers: tuple[float, ...],
    reclaims: tuple[float, ...],
    context: dict[str, float],
) -> None:
    if not is_finite(anchor) or anchor <= 0:
        return
    close = float(session.close[index])
    low = float(session.low[index])
    if anchor > close + 0.05:
        return
    if close - anchor > 0.18:
        return
    for buffer_cents in buffers:
        if low > anchor + buffer_cents:
            continue
        for reclaim_cents in reclaims:
            if close < anchor + reclaim_cents:
                continue
            for anchor_offset_cents in anchor_offsets:
                anchored_limit = anchor + anchor_offset_cents / 100.0
                for offset_cents in offsets:
                    static_limit = close - offset_cents / 100.0
                    limit_price = min(static_limit, anchored_limit)
                    if limit_price >= close:
                        continue
                    for timeout in timeouts:
                        add_order(
                            rows,
                            seen,
                            motif,
                            (
                                f"{variant_prefix}_buf{cents_label(buffer_cents)}_"
                                f"reclaim{cents_label(reclaim_cents)}_"
                                f"anch{anchor_offset_cents:02d}c_off{offset_cents:02d}c_to{timeout}"
                            ),
                            session_date,
                            session,
                            index,
                            limit_price,
                            timeout,
                            anchor_name=anchor_name,
                            anchor_price=anchor,
                            context=context,
                        )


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
    *,
    anchor_name: str,
    anchor_price: float,
    context: dict[str, float],
) -> None:
    close = float(session.close[signal_index])
    limit_price = round_cent(limit_price)
    key = (motif, variant, session_date, signal_index, limit_price)
    if key in seen:
        return
    seen.add(key)
    row = {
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
        "distance_from_day_high_pct": (
            rolling_high(session, signal_index, signal_index + 1, include_current=True) - close
        )
        / max(close, 1e-9),
        "distance_from_day_low_pct": (
            close - rolling_low(session, signal_index, signal_index + 1, include_current=True)
        )
        / max(close, 1e-9),
        "limit_distance_from_signal_close_cents": round(abs(close - limit_price) * 100.0, 6),
        "anchor_name": anchor_name,
        "anchor_price": round_cent(anchor_price),
        "anchor_distance_from_signal_close_cents": round((close - anchor_price) * 100.0, 6),
    }
    row.update(context)
    rows.append(row)


def bullish_followthrough_bar(
    session: Any,
    index: int,
    *,
    close_pos_min: float,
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
    if float(session.volume_ratio_20[index]) < min_volume_ratio:
        return False
    return True


def previous_move_pct(session: Any, index: int, lookback: int) -> float:
    if index < lookback:
        return 0.0
    previous = float(session.close[index - lookback])
    return pct_change(float(session.close[index]), previous)


def rolling_range_pos(session: Any, index: int, lookback: int) -> float:
    high = rolling_high(session, index, lookback, include_current=True)
    low = rolling_low(session, index, lookback, include_current=True)
    return bar_close_pos(high, low, float(session.close[index]))


def rolling_high(session: Any, index: int, lookback: int, *, include_current: bool) -> float:
    end = index + 1 if include_current else index
    start = max(0, end - lookback)
    if end <= start:
        return math.nan
    return max(float(value) for value in session.high[start:end])


def rolling_low(session: Any, index: int, lookback: int, *, include_current: bool) -> float:
    end = index + 1 if include_current else index
    start = max(0, end - lookback)
    if end <= start:
        return math.nan
    return min(float(value) for value in session.low[start:end])


def rolling_low_range(session: Any, start_index: int, end_index: int) -> float:
    start = max(0, start_index)
    end = min(len(session), end_index + 1)
    if end <= start:
        return math.nan
    return min(float(value) for value in session.low[start:end])


def fraction_above_vwap(session: Any, index: int, lookback: int) -> float:
    start = max(0, index - lookback + 1)
    values = [
        1.0 if float(session.close[item]) >= float(session.vwap[item]) else 0.0
        for item in range(start, index + 1)
    ]
    if not values:
        return 0.0
    return sum(values) / len(values)


def pct_change(current: float, previous: float) -> float:
    return (current - previous) / max(previous, 1e-9)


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


def is_finite(value: float) -> bool:
    return math.isfinite(float(value))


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
            "anchor_name",
            "anchor_price",
            "anchor_distance_from_signal_close_cents",
            "drive_minutes",
            "drive_return_pct",
            "drive_close_pos",
            "breakout_age_bars",
            "impulse_lookback",
            "impulse_move_pct",
            "breakout_lookback",
            "breakout_level",
            "breakout_close_distance_pct",
        ]
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Momentum Pullback Orders",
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
        "## Motifs",
        "",
        "- `opening_drive_pullback_limit`: positive opening drive, then a later pullback/reclaim near VWAP/EMA/opening-drive anchors.",
        "- `trend_ema_pullback_limit`: EMA-aligned intraday trend with a limit entry near EMA/VWAP support after impulse.",
        "- `breakout_retest_followthrough_limit`: prior rolling high breakout followed by retest/reclaim.",
        "- `vwap_trend_pullback_limit`: positive session trend, mostly above VWAP, then VWAP pullback/reclaim.",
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
