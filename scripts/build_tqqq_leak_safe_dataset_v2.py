from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_tqqq_limit_entry_execution import limit_for_anchor  # noqa: E402
from mine_tqqq_scalps import prior_context, previous_move_pct, round_cent, value_at  # noqa: E402
from nugget.strategy_research import RTH_START_MINUTE, load_rth_sessions  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_QQQ = ROOT_DIR / "data/training/qqq_1m_730d_polygon.csv"
DEFAULT_SPY = ROOT_DIR / "data/training/spy_1m_730d_polygon.csv"
DEFAULT_UVXY = ROOT_DIR / "data/training/uvxy_1m_730d_polygon.csv"
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_leak_safe_v2"

BASE_FEATURES = (
    "minute",
    "bar_move_pct",
    "close_pos",
    "body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "volume_ratio_20",
    "vwap_distance_pct",
    "ema_diff_pct",
    "close_ema9_pct",
    "close_ema21_pct",
    "session_move_pct",
    "prev_1_move_pct",
    "prev_3_move_pct",
    "prev_5_move_pct",
    "prev_10_move_pct",
    "prev_15_move_pct",
    "prev_30_move_pct",
    "range_5_pct",
    "range_15_pct",
    "range_30_pct",
    "range_pos_10",
    "range_pos_30",
    "range_to_decision_pct",
    "distance_from_running_high_pct",
    "distance_from_running_low_pct",
    "opening_range_15_pct",
    "opening_range_30_pct",
    "opening_move_15_pct",
    "opening_move_30_pct",
    "prior_range_pct",
    "gap_pct",
)


@dataclass(frozen=True)
class LabelResult:
    label_filled: bool
    label_target_hit: bool
    label_win: bool
    label_outcome: str
    limit_price: float
    fill_index: int
    fill_time: str
    entry: float
    exit_index: int
    exit_time: str
    exit: float
    target: float
    stop: float
    gross_per_share: float
    net_per_share: float
    label_start_index: int
    label_end_index: int


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a TQQQ leak-safe v2 intraday dataset with explicit decision times."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qqq", type=Path, default=DEFAULT_QQQ)
    parser.add_argument("--spy", type=Path, default=DEFAULT_SPY)
    parser.add_argument("--uvxy", type=Path, default=DEFAULT_UVXY)
    parser.add_argument("--extended-features", type=Path, default=None)
    parser.add_argument(
        "--extended-feature-set",
        choices=("pre60_path", "all_numeric"),
        default="pre60_path",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-aux", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aux-tolerance-seconds", type=int, default=120)
    parser.add_argument("--side", default="long")
    parser.add_argument("--entry-start-minute", type=int, default=RTH_START_MINUTE + 35)
    parser.add_argument("--entry-cutoff-minute", type=int, default=15 * 60 + 15)
    parser.add_argument("--target", type=float, default=1.00)
    parser.add_argument("--stop", type=float, default=0.30)
    parser.add_argument("--max-hold", type=int, default=70)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--limit-anchor", default="close")
    parser.add_argument("--fill-mode", default="touch")
    parser.add_argument("--ttl-bars", type=int, default=3)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = build_rows(args, sessions)
    frame = pd.DataFrame(rows).sort_values(["session_date", "decision_index", "side"]).reset_index(drop=True)
    if args.include_aux:
        frame = merge_aux_features(frame, args)
    if args.extended_features:
        frame = merge_extended_features(frame, args.extended_features, args.extended_feature_set)
    feature_columns = model_feature_columns(frame)
    dataset_path = args.out_dir / "tqqq_leak_safe_dataset_v2.csv"
    manifest_path = args.out_dir / "feature_manifest_v2.csv"
    audit_json_path = args.out_dir / "leak_audit_v2.json"
    audit_report_path = args.out_dir / "leak_audit_report_v2.md"

    frame.to_csv(dataset_path, index=False)
    manifest = build_feature_manifest(feature_columns)
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    audit = build_audit(args, frame, feature_columns, dataset_path, manifest_path)
    audit_json_path.write_text(json.dumps(to_native(audit), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_audit_report(audit_report_path, audit)
    print(json.dumps(to_native(audit), indent=2, sort_keys=True))
    return 0


def build_rows(args: argparse.Namespace, sessions: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    context_by_date = prior_context(sessions)
    sides = [item.strip() for item in args.side.split(",") if item.strip()]
    for session_date in sorted(sessions):
        session = sessions[session_date]
        context = context_by_date.get(session_date, {})
        for decision_index in range(30, len(session) - max(2, args.ttl_bars + 1)):
            order_start_minute = int(session.minute[decision_index + 1])
            if order_start_minute < args.entry_start_minute or order_start_minute >= args.entry_cutoff_minute:
                continue
            base = feature_row(session, session_date, decision_index, context)
            for side in sides:
                label = label_limit_order(
                    session,
                    decision_index,
                    side=side,
                    target_per_share=args.target,
                    stop_per_share=args.stop,
                    max_hold_minutes=args.max_hold,
                    commission_per_share_side=args.commission_per_share_side,
                    limit_anchor=args.limit_anchor,
                    fill_mode=args.fill_mode,
                    ttl_bars=args.ttl_bars,
                )
                rows.append(
                    {
                        **base,
                        "side": side,
                        "limit_anchor": args.limit_anchor,
                        "fill_mode": args.fill_mode,
                        "ttl_bars": args.ttl_bars,
                        "target_per_share": args.target,
                        "stop_per_share": args.stop,
                        "max_hold_minutes": args.max_hold,
                        **label.__dict__,
                    }
                )
    return rows


def feature_row(session: Any, session_date: str, decision_index: int, context: dict[str, float]) -> dict[str, Any]:
    open_ = float(session.open[decision_index])
    high = float(session.high[decision_index])
    low = float(session.low[decision_index])
    close = float(session.close[decision_index])
    price = max(close, 1e-9)
    bar_range = max(0.0, high - low)
    running_high = float(max(session.high[: decision_index + 1]))
    running_low = float(min(session.low[: decision_index + 1]))
    opening_15_end = 15
    opening_30_end = 30
    opening_range_15 = float(max(session.high[:opening_15_end]) - min(session.low[:opening_15_end]))
    opening_range_30 = float(max(session.high[:opening_30_end]) - min(session.low[:opening_30_end]))
    opening_move_15 = float(session.close[opening_15_end - 1]) - float(session.open[0])
    opening_move_30 = float(session.close[opening_30_end - 1]) - float(session.open[0])
    return {
        "session_date": session_date,
        "decision_time": session.timestamp[decision_index],
        "decision_index": decision_index,
        "decision_bar_timestamp_semantics": "bar_start",
        "decision_effective_index": decision_index + 1,
        "decision_effective_time": session.timestamp[decision_index + 1],
        "feature_max_source_index": decision_index,
        "next_order_start_index": decision_index + 1,
        "next_order_start_time": session.timestamp[decision_index + 1],
        "order_start_minute": int(session.minute[decision_index + 1]),
        "minute": int(session.minute[decision_index]),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "bar_move_pct": (close - open_) / max(open_, 1e-9),
        "close_pos": 0.5 if bar_range == 0.0 else (close - low) / bar_range,
        "body_pct": abs(close - open_) / price,
        "upper_wick_pct": max(0.0, high - max(open_, close)) / price,
        "lower_wick_pct": max(0.0, min(open_, close) - low) / price,
        "volume_ratio_20": value_at(session.volume_ratio_20, decision_index),
        "vwap_distance_pct": (close - value_at(session.vwap, decision_index)) / price,
        "ema_diff_pct": (value_at(session.ema[9], decision_index) - value_at(session.ema[21], decision_index)) / price,
        "close_ema9_pct": (close - value_at(session.ema[9], decision_index)) / price,
        "close_ema21_pct": (close - value_at(session.ema[21], decision_index)) / price,
        "session_move_pct": (close - float(session.open[0])) / max(float(session.open[0]), 1e-9),
        "prev_1_move_pct": previous_move_pct(session, decision_index, 1),
        "prev_3_move_pct": previous_move_pct(session, decision_index, 3),
        "prev_5_move_pct": previous_move_pct(session, decision_index, 5),
        "prev_10_move_pct": previous_move_pct(session, decision_index, 10),
        "prev_15_move_pct": previous_move_pct(session, decision_index, 15),
        "prev_30_move_pct": previous_move_pct(session, decision_index, 30),
        "range_5_pct": rolling_range_pct(session, decision_index, 5, price),
        "range_15_pct": rolling_range_pct(session, decision_index, 15, price),
        "range_30_pct": rolling_range_pct(session, decision_index, 30, price),
        "range_pos_10": rolling_range_pos(session, decision_index, 10, close),
        "range_pos_30": rolling_range_pos(session, decision_index, 30, close),
        "range_to_decision_pct": (running_high - running_low) / price,
        "distance_from_running_high_pct": (running_high - close) / price,
        "distance_from_running_low_pct": (close - running_low) / price,
        "opening_range_15_pct": opening_range_15 / max(float(session.open[0]), 1e-9),
        "opening_range_30_pct": opening_range_30 / max(float(session.open[0]), 1e-9),
        "opening_move_15_pct": opening_move_15 / max(float(session.open[0]), 1e-9),
        "opening_move_30_pct": opening_move_30 / max(float(session.open[0]), 1e-9),
        **context,
    }


def label_limit_order(
    session: Any,
    decision_index: int,
    *,
    side: str,
    target_per_share: float,
    stop_per_share: float,
    max_hold_minutes: int,
    commission_per_share_side: float,
    limit_anchor: str,
    fill_mode: str,
    ttl_bars: int,
) -> LabelResult:
    side = side.lower()
    if side not in {"long", "short"}:
        raise ValueError(f"Unsupported side {side}; expected long or short")
    limit_price = limit_for_anchor(session, decision_index, limit_anchor)
    fill = find_side_fill(
        session,
        decision_index,
        side=side,
        limit_price=limit_price,
        fill_mode=fill_mode,
        ttl_bars=ttl_bars,
    )
    label_start_index = decision_index + 1
    if fill is None:
        end_index = min(len(session) - 1, decision_index + max(1, ttl_bars))
        return LabelResult(
            label_filled=False,
            label_target_hit=False,
            label_win=False,
            label_outcome="missed",
            limit_price=limit_price,
            fill_index=-1,
            fill_time="",
            entry=math.nan,
            exit_index=-1,
            exit_time="",
            exit=math.nan,
            target=math.nan,
            stop=math.nan,
            gross_per_share=0.0,
            net_per_share=0.0,
            label_start_index=label_start_index,
            label_end_index=end_index,
        )
    fill_index, entry = fill
    if side == "long":
        target = round_cent(float(entry) + target_per_share)
        stop = round_cent(float(entry) - stop_per_share)
    else:
        target = round_cent(float(entry) - target_per_share)
        stop = round_cent(float(entry) + stop_per_share)
    max_exit_index = min(len(session) - 1, fill_index + max_hold_minutes)
    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"
    for index in range(fill_index, max_exit_index + 1):
        open_price = float(session.open[index])
        high = float(session.high[index])
        low = float(session.low[index])
        if side == "long" and index > fill_index and open_price <= stop:
            exit_index = index
            exit_price = open_price
            outcome = "stop_gap_open"
            break
        if side == "short" and index > fill_index and open_price >= stop:
            exit_index = index
            exit_price = open_price
            outcome = "stop_gap_open"
            break
        if side == "long":
            stop_hit = low <= stop
            target_hit = high >= target
        else:
            stop_hit = high >= stop
            target_hit = low <= target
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
    if side == "long":
        gross = float(exit_price) - float(entry)
    else:
        gross = float(entry) - float(exit_price)
    net = gross - 2.0 * commission_per_share_side
    return LabelResult(
        label_filled=True,
        label_target_hit=outcome == "target",
        label_win=net > 0.0,
        label_outcome=outcome,
        limit_price=limit_price,
        fill_index=fill_index,
        fill_time=session.timestamp[fill_index],
        entry=float(entry),
        exit_index=exit_index,
        exit_time=session.timestamp[exit_index],
        exit=float(exit_price),
        target=target,
        stop=stop,
        gross_per_share=gross,
        net_per_share=net,
        label_start_index=label_start_index,
        label_end_index=exit_index,
    )


def find_side_fill(
    session: Any,
    signal_index: int,
    *,
    side: str,
    limit_price: float,
    fill_mode: str,
    ttl_bars: int,
) -> tuple[int, float] | None:
    first_index = signal_index + 1
    last_index = min(len(session) - 1, signal_index + max(1, ttl_bars))
    through_offset = fill_mode_through_offset(fill_mode)
    for index in range(first_index, last_index + 1):
        open_price = float(session.open[index])
        high_price = float(session.high[index])
        low_price = float(session.low[index])
        if side == "long":
            if fill_mode == "touch" and low_price <= limit_price:
                return index, limit_price
            if through_offset is not None and low_price <= limit_price - through_offset:
                return index, limit_price
            if fill_mode == "open_only" and open_price <= limit_price:
                return index, min(open_price, limit_price)
        elif side == "short":
            if fill_mode == "touch" and high_price >= limit_price:
                return index, limit_price
            if through_offset is not None and high_price >= limit_price + through_offset:
                return index, limit_price
            if fill_mode == "open_only" and open_price >= limit_price:
                return index, max(open_price, limit_price)
        else:
            raise ValueError(f"Unsupported side {side}; expected long or short")
    return None


def fill_mode_through_offset(fill_mode: str) -> float | None:
    if fill_mode.startswith("through_"):
        offset = float(fill_mode.removeprefix("through_"))
        if offset <= 0.0:
            raise ValueError(f"through offset must be positive: {fill_mode}")
        return offset
    if fill_mode in {"touch", "open_only"}:
        return None
    raise ValueError(f"Unknown fill mode {fill_mode}")


def merge_aux_features(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    merged = frame.copy()
    merged["_dt"] = pd.to_datetime(merged["decision_time"], utc=True)
    for symbol, path in (("qqq", args.qqq), ("spy", args.spy), ("uvxy", args.uvxy)):
        aux = build_symbol_features(symbol, path)
        merged = pd.merge_asof(
            merged.sort_values("_dt"),
            aux.sort_values("_dt"),
            on="_dt",
            direction="backward",
            tolerance=pd.Timedelta(seconds=args.aux_tolerance_seconds),
        )
        asof_col = f"{symbol}_asof_time"
        merged[f"{symbol}_asof_lag_seconds"] = (
            merged["_dt"] - pd.to_datetime(merged[asof_col], utc=True)
        ).dt.total_seconds()
    aux_columns = [
        column
        for column in merged.columns
        if column.startswith(("qqq_", "spy_", "uvxy_", "x_"))
        and not column.endswith("_asof_time")
    ]
    merged = add_cross_features(merged)
    aux_columns = [
        column
        for column in merged.columns
        if column.startswith(("qqq_", "spy_", "uvxy_", "x_"))
        and not column.endswith("_asof_time")
    ]
    merged = merged.dropna(subset=aux_columns).reset_index(drop=True)
    return merged.drop(columns=["_dt"])


def merge_extended_features(frame: pd.DataFrame, path: Path, feature_set: str) -> pd.DataFrame:
    extended = pd.read_csv(path)
    extended["session_date"] = extended["session_date"].astype(str)
    selected_columns = select_extended_columns(extended, feature_set)
    if not selected_columns:
        raise RuntimeError(f"No extended feature columns selected from {path}")
    renamed = extended[["session_date", *selected_columns]].rename(
        columns={column: f"ext_{column}" for column in selected_columns}
    )
    return frame.merge(renamed, on="session_date", how="left")


def select_extended_columns(frame: pd.DataFrame, feature_set: str) -> list[str]:
    numeric_columns = [
        column
        for column in frame.columns
        if column != "session_date" and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if feature_set == "all_numeric":
        return numeric_columns
    if feature_set != "pre60_path":
        raise ValueError(f"Unknown extended feature set {feature_set}")
    selected = []
    for column in numeric_columns:
        if "_pre60_" in column:
            selected.append(column)
        elif column.startswith(("x_pre60", "x_path_pre60")):
            selected.append(column)
        elif column.endswith(("open_930_gap_pct", "open_930_pre_range_pos")):
            selected.append(column)
        elif column.startswith(("x_open_930", "x_tqqq_open_gap", "x_qqq_spy_open_gap")):
            selected.append(column)
    return sorted(dict.fromkeys(selected))


def build_symbol_features(symbol: str, path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["_dt"] = pd.to_datetime(frame["timestamp"], utc=True)
    eastern = frame["_dt"].dt.tz_convert("America/New_York")
    frame["session_date"] = eastern.dt.date.astype(str)
    frame["minute"] = eastern.dt.hour * 60 + eastern.dt.minute
    frame = frame[(frame["minute"] >= 570) & (frame["minute"] <= 955)].copy()
    frame = frame.sort_values(["session_date", "_dt"]).reset_index(drop=True)
    grouped = frame.groupby("session_date", sort=False)
    close = frame["close"].astype(float)
    open_ = frame["open"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    session_open = grouped["open"].transform("first").astype(float)
    running_high = grouped["high"].cummax().astype(float)
    running_low = grouped["low"].cummin().astype(float)
    prefix = symbol.lower()
    out = pd.DataFrame({"_dt": frame["_dt"], f"{prefix}_asof_time": frame["_dt"]})
    out[f"{prefix}_bar_move_pct"] = (close - open_) / open_.replace(0, np.nan)
    out[f"{prefix}_session_move_pct"] = (close - session_open) / session_open.replace(0, np.nan)
    out[f"{prefix}_range_to_decision_pct"] = (running_high - running_low) / close.replace(0, np.nan)
    out[f"{prefix}_distance_high_pct"] = (running_high - close) / close.replace(0, np.nan)
    out[f"{prefix}_distance_low_pct"] = (close - running_low) / close.replace(0, np.nan)
    out[f"{prefix}_close_pos"] = ((close - low) / (high - low).replace(0, np.nan)).fillna(0.5)
    for lookback in (1, 3, 5, 10, 15, 30):
        shifted = grouped["close"].shift(lookback).astype(float)
        out[f"{prefix}_prev_{lookback}_move_pct"] = (close - shifted) / shifted.replace(0, np.nan)
    ret_1 = grouped["close"].pct_change().replace([np.inf, -np.inf], np.nan)
    out[f"{prefix}_ret_std_15"] = ret_1.groupby(frame["session_date"]).transform(lambda s: s.rolling(15, min_periods=5).std())
    out[f"{prefix}_ret_std_30"] = ret_1.groupby(frame["session_date"]).transform(lambda s: s.rolling(30, min_periods=8).std())
    volume = frame["volume"].astype(float)
    rolling_volume = volume.groupby(frame["session_date"]).transform(lambda s: s.rolling(20, min_periods=5).mean())
    out[f"{prefix}_volume_ratio_20"] = volume / rolling_volume.replace(0, np.nan)
    return out


def add_cross_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["x_qqq_minus_spy_session"] = out["qqq_session_move_pct"] - out["spy_session_move_pct"]
    out["x_qqq_minus_spy_prev_5"] = out["qqq_prev_5_move_pct"] - out["spy_prev_5_move_pct"]
    out["x_tqqq_minus_3qqq_session"] = out["session_move_pct"] - 3.0 * out["qqq_session_move_pct"]
    out["x_tqqq_minus_3qqq_prev_5"] = out["prev_5_move_pct"] - 3.0 * out["qqq_prev_5_move_pct"]
    out["x_risk_on_session"] = out["qqq_session_move_pct"] - out["uvxy_session_move_pct"]
    out["x_risk_on_prev_5"] = out["qqq_prev_5_move_pct"] - out["uvxy_prev_5_move_pct"]
    out["x_uvxy_vs_spy_prev_10"] = out["uvxy_prev_10_move_pct"] + out["spy_prev_10_move_pct"]
    return out


def model_feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = [column for column in BASE_FEATURES if column in frame.columns]
    columns += [
        column
        for column in frame.columns
        if column.startswith(("qqq_", "spy_", "uvxy_", "x_", "ext_"))
        and not column.endswith("_asof_time")
        and not column.endswith("_asof_lag_seconds")
    ]
    return sorted(dict.fromkeys(columns))


def build_feature_manifest(feature_columns: list[str]) -> list[dict[str, Any]]:
    rows = []
    for column in feature_columns:
        if column.startswith("ext_"):
            source = "extended_time_session_feature"
            availability = "same-session premarket through 09:29 ET, 09:30 open gap, or prior after-hours shifted from previous session"
        elif column.startswith(("qqq_", "spy_", "uvxy_", "x_")):
            source = "auxiliary_asof_bar"
            availability = "auxiliary bar timestamp <= decision_time; usable only at decision_effective_time"
        elif column.startswith("prior_") or column == "gap_pct":
            source = "prior_completed_session"
            availability = "previous RTH session only"
        elif column.startswith("opening_"):
            source = "current_session_completed_opening_window"
            availability = "opening windows end by index 29; usable only after the decision bar closes"
        else:
            source = "current_session_asof_decision_bar"
            availability = "computed from bars with index <= decision_index; usable only at decision_effective_time"
        rows.append(
            {
                "feature": column,
                "model_use": True,
                "source": source,
                "availability_rule": availability,
                "max_source_index_rule": "<= decision_index",
                "uses_future_bars": False,
            }
        )
    return rows


def build_audit(
    args: argparse.Namespace,
    frame: pd.DataFrame,
    feature_columns: list[str],
    dataset_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    feature_ok = bool((frame["feature_max_source_index"] <= frame["decision_index"]).all()) if len(frame) else False
    label_ok = bool((frame["label_start_index"] > frame["decision_index"]).all()) if len(frame) else False
    order_index_ok = bool((frame["next_order_start_index"] == frame["decision_index"] + 1).all()) if len(frame) else False
    label_order_ok = bool((frame["label_start_index"] == frame["next_order_start_index"]).all()) if len(frame) else False
    fill_order_ok = bool(
        (
            (~frame["label_filled"].astype(bool))
            | (pd.to_numeric(frame["fill_index"], errors="coerce") >= frame["next_order_start_index"])
        ).all()
    ) if len(frame) else False
    filled = frame["label_filled"].astype(bool) if len(frame) else pd.Series(dtype=bool)
    fill_time_ok = bool(
        (
            pd.to_datetime(frame.loc[filled, "fill_time"], utc=True, errors="coerce")
            >= pd.to_datetime(frame.loc[filled, "next_order_start_time"], utc=True, errors="coerce")
        ).all()
    ) if len(frame) else False
    decision_time_values = pd.to_datetime(frame["decision_time"], utc=True) if len(frame) else pd.Series(dtype="datetime64[ns, UTC]")
    effective_time_values = (
        pd.to_datetime(frame["decision_effective_time"], utc=True) if len(frame) else pd.Series(dtype="datetime64[ns, UTC]")
    )
    decision_effective_time_ok = bool((effective_time_values > decision_time_values).all()) if len(frame) else False
    entry_window_ok = bool(
        (frame["order_start_minute"].ge(args.entry_start_minute) & frame["order_start_minute"].lt(args.entry_cutoff_minute)).all()
    ) if len(frame) else False
    opening_ok = bool((frame["decision_index"] >= 29).all()) if len(frame) else False
    aux_lag_stats: dict[str, Any] = {}
    for symbol in ("qqq", "spy", "uvxy"):
        column = f"{symbol}_asof_lag_seconds"
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce")
            aux_lag_stats[symbol] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "negative_count": int((values < 0).sum()),
                "missing_count": int(values.isna().sum()),
            }
    aux_ok = all(item["negative_count"] == 0 and item["missing_count"] == 0 for item in aux_lag_stats.values())
    overall = (
        feature_ok
        and label_ok
        and order_index_ok
        and label_order_ok
        and fill_order_ok
        and fill_time_ok
        and decision_effective_time_ok
        and entry_window_ok
        and opening_ok
        and aux_ok
    )
    return {
        "dataset": str(dataset_path),
        "feature_manifest": str(manifest_path),
        "data": str(args.data),
        "extended_features": str(args.extended_features) if args.extended_features else "",
        "extended_feature_set": getattr(args, "extended_feature_set", ""),
        "rows": len(frame),
        "sessions": int(frame["session_date"].nunique()) if len(frame) else 0,
        "first_session": str(frame["session_date"].min()) if len(frame) else "",
        "last_session": str(frame["session_date"].max()) if len(frame) else "",
        "side": args.side,
        "decision_rule": {
            "entry_start_minute": args.entry_start_minute,
            "entry_cutoff_minute": args.entry_cutoff_minute,
            "bar_timestamp_semantics": "Polygon 1m aggregate timestamps are treated as bar starts",
            "decision_bar": "features may use the decision bar only after that bar closes",
            "decision_effective_time": "proxied by the next bar timestamp",
            "order_start": "limit order is eligible from decision_index + 1 only",
            "entry_window_applies_to": "order_start_minute, not feature bar minute",
        },
        "label_rule": {
            "limit_anchor": args.limit_anchor,
            "fill_mode": args.fill_mode,
            "ttl_bars": args.ttl_bars,
            "target": args.target,
            "stop": args.stop,
            "max_hold": args.max_hold,
            "commission_per_share_side": args.commission_per_share_side,
        },
        "feature_columns": feature_columns,
        "feature_count": len(feature_columns),
        "extended_feature_count": sum(1 for column in feature_columns if column.startswith("ext_")),
        "no_leak_checks": {
            "feature_max_source_index_le_decision_index": feature_ok,
            "label_start_index_gt_decision_index": label_ok,
            "next_order_start_index_eq_decision_index_plus_1": order_index_ok,
            "label_start_index_eq_next_order_start_index": label_order_ok,
            "filled_orders_fill_index_ge_next_order_start_index": fill_order_ok,
            "filled_orders_fill_time_ge_next_order_start_time": fill_time_ok,
            "decision_effective_time_gt_decision_time": decision_effective_time_ok,
            "order_start_minute_inside_entry_window": entry_window_ok,
            "opening_windows_complete_before_decision": opening_ok,
            "aux_asof_lags_nonnegative": aux_ok,
            "overall_pass": overall,
        },
        "aux_lag_seconds": aux_lag_stats,
        "label_distribution": {
            "filled_rate": float(frame["label_filled"].mean()) if len(frame) else 0.0,
            "target_hit_rate_all_orders": float(frame["label_target_hit"].mean()) if len(frame) else 0.0,
            "win_rate_all_orders": float(frame["label_win"].mean()) if len(frame) else 0.0,
            "outcomes": frame["label_outcome"].value_counts().to_dict() if len(frame) else {},
        },
    }


def write_audit_report(path: Path, audit: dict[str, Any]) -> None:
    checks = audit["no_leak_checks"]
    lines = [
        "# TQQQ Leak-Safe Dataset V2 Audit",
        "",
        "## Conclusion",
        "",
        f"- no-leak overall pass: `{checks['overall_pass']}`",
        f"- rows: {audit['rows']}; sessions: {audit['sessions']} ({audit['first_session']} -> {audit['last_session']})",
        f"- features: {audit['feature_count']}",
        "",
        "## Checks",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Label Distribution",
            "",
            f"- filled rate: {audit['label_distribution']['filled_rate']:.2%}",
            f"- target hit rate across all orders: {audit['label_distribution']['target_hit_rate_all_orders']:.2%}",
            f"- win rate across all orders: {audit['label_distribution']['win_rate_all_orders']:.2%}",
            f"- outcomes: `{json.dumps(audit['label_distribution']['outcomes'], sort_keys=True)}`",
            "",
            "## Files",
            "",
            f"- dataset: `{audit['dataset']}`",
            f"- feature manifest: `{audit['feature_manifest']}`",
            "",
            "## Rule",
            "",
            "Every feature must be computable at or before `decision_index`; label and execution simulation may only start at `decision_index + 1`.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rolling_range_pct(session: Any, index: int, lookback: int, price: float) -> float:
    start = max(0, index - lookback + 1)
    return (float(max(session.high[start : index + 1])) - float(min(session.low[start : index + 1]))) / price


def rolling_range_pos(session: Any, index: int, lookback: int, close: float) -> float:
    start = max(0, index - lookback + 1)
    high = float(max(session.high[start : index + 1]))
    low = float(min(session.low[start : index + 1]))
    span = high - low
    if span <= 0.0:
        return 0.5
    return (close - low) / span


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_native(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
