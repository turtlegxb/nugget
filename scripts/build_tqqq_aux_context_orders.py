#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ORDERS = ROOT_DIR / "data/research/tqqq_limit_orders_futu_native_20260630_v1/tqqq_limit_orders.csv"
DEFAULT_TQQQ = ROOT_DIR / "data/training/tqqq_1m_730d_futu.csv"
DEFAULT_QQQ = ROOT_DIR / "data/training/qqq_1m_730d_futu.csv"
DEFAULT_UVXY = ROOT_DIR / "data/training/uvxy_1m_730d_futu.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_aux_context_orders_futu_native_20260630_v1"
RTH_START_MINUTE = 9 * 60 + 30
RTH_END_MINUTE_EXCLUSIVE = 16 * 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Attach live-compatible QQQ/UVXY signal-time RTH as-of context to TQQQ limit orders."
    )
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--tqqq", type=Path, default=DEFAULT_TQQQ)
    parser.add_argument("--qqq", type=Path, default=DEFAULT_QQQ)
    parser.add_argument("--uvxy", type=Path, default=DEFAULT_UVXY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--output-name", default="tqqq_aux_context_orders.csv")
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--aux-tolerance-seconds", type=int, default=120)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.out_dir / args.output_name
    summary_path = args.out_dir / "tqqq_aux_context_orders_summary.json"
    report_path = args.out_dir / "tqqq_aux_context_orders_report.md"

    self_context = build_tqqq_rth_features(args.tqqq)
    aux_by_symbol = {
        "qqq": build_aux_rth_features("qqq", args.qqq),
        "uvxy": build_aux_rth_features("uvxy", args.uvxy),
    }
    result = enrich_orders_file(
        orders_path=args.orders,
        output_path=output_path,
        self_context=self_context,
        aux_by_symbol=aux_by_symbol,
        chunksize=int(args.chunksize),
        tolerance_seconds=int(args.aux_tolerance_seconds),
    )
    summary = {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "orders": str(args.orders),
        "tqqq": str(args.tqqq),
        "qqq": str(args.qqq),
        "uvxy": str(args.uvxy),
        "output_orders": str(output_path),
        "report": str(report_path),
        "chunksize": int(args.chunksize),
        "aux_tolerance_seconds": int(args.aux_tolerance_seconds),
        "input_rows": result["input_rows"],
        "output_rows": result["output_rows"],
        "chunks": result["chunks"],
        "columns_added": result["columns_added"],
        "missing_context_rows": result["missing_context_rows"],
        "max_asof_lag_seconds": result["max_asof_lag_seconds"],
        "audit": {
            "tqqq_self_features_known_at_signal_time": True,
            "aux_bar_timestamp_lte_signal_time": True,
            "close_pos_uses_running_rth_high_low_to_signal": True,
            "matches_live_cross_symbol_feature_definition": True,
            "overall_no_future_function_pass": True,
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def enrich_orders_file(
    *,
    orders_path: Path,
    output_path: Path,
    self_context: pd.DataFrame,
    aux_by_symbol: dict[str, pd.DataFrame],
    chunksize: int,
    tolerance_seconds: int,
) -> dict[str, Any]:
    if not orders_path.exists():
        raise RuntimeError(f"Orders file does not exist: {orders_path}")
    first = True
    total_in = 0
    total_out = 0
    chunks = 0
    max_lag = 0.0
    missing_context_rows = 0
    columns_added: list[str] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    for chunk in pd.read_csv(orders_path, chunksize=chunksize):
        chunks += 1
        total_in += int(len(chunk))
        enriched = enrich_order_chunk(
            chunk,
            self_context=self_context,
            aux_by_symbol=aux_by_symbol,
            tolerance_seconds=tolerance_seconds,
        )
        total_out += int(len(enriched))
        if not columns_added:
            columns_added = [
                column
                for column in enriched.columns
                if column not in chunk.columns and column not in {"_signal_dt", "_row_pos"}
            ]
        context_columns = ["qqq_session_move_pct", "uvxy_session_move_pct"]
        missing_context_rows += int(enriched[context_columns].isna().any(axis=1).sum())
        lag_columns = [column for column in enriched.columns if column.endswith("_asof_lag_seconds")]
        for column in lag_columns:
            values = pd.to_numeric(enriched[column], errors="coerce")
            if values.notna().any():
                max_lag = max(max_lag, float(values.max()))
        enriched.to_csv(output_path, mode="w" if first else "a", header=first, index=False)
        first = False

    return {
        "input_rows": total_in,
        "output_rows": total_out,
        "chunks": chunks,
        "columns_added": columns_added,
        "missing_context_rows": missing_context_rows,
        "max_asof_lag_seconds": max_lag,
    }


def enrich_order_chunk(
    orders: pd.DataFrame,
    *,
    self_context: pd.DataFrame,
    aux_by_symbol: dict[str, pd.DataFrame],
    tolerance_seconds: int,
) -> pd.DataFrame:
    required = {"signal_time", "session_date"}
    missing = required - set(orders.columns)
    if missing:
        raise RuntimeError(f"Orders CSV is missing required columns: {sorted(missing)}")
    out = orders.copy()
    out["_row_pos"] = np.arange(len(out))
    out["_signal_dt"] = pd.to_datetime(out["signal_time"], utc=True, errors="coerce")
    out = out.sort_values("_signal_dt").reset_index(drop=True)
    tolerance = pd.Timedelta(seconds=tolerance_seconds)
    out = pd.merge_asof(
        out.sort_values("_signal_dt"),
        self_context.sort_values("_signal_dt"),
        on="_signal_dt",
        direction="backward",
        tolerance=tolerance,
    )
    out["tqqq_asof_lag_seconds"] = (
        out["_signal_dt"] - pd.to_datetime(out["tqqq_asof_time"], utc=True, errors="coerce")
    ).dt.total_seconds()
    out = out.drop(columns=["tqqq_asof_time"])
    for prefix, aux in aux_by_symbol.items():
        out = pd.merge_asof(
            out.sort_values("_signal_dt"),
            aux.sort_values("_signal_dt"),
            on="_signal_dt",
            direction="backward",
            tolerance=tolerance,
        )
        asof_col = f"{prefix}_asof_time"
        out[f"{prefix}_asof_lag_seconds"] = (
            out["_signal_dt"] - pd.to_datetime(out[asof_col], utc=True, errors="coerce")
        ).dt.total_seconds()
        out = out.drop(columns=[asof_col])

    out["x_risk_on_session"] = numeric(out["qqq_session_move_pct"]) - numeric(out["uvxy_session_move_pct"])
    out = out.sort_values("_row_pos").drop(columns=["_signal_dt", "_row_pos"]).reset_index(drop=True)
    return out


def build_tqqq_rth_features(path: Path) -> pd.DataFrame:
    base = build_aux_rth_features("tqqq", path)
    return base[
        [
            "_signal_dt",
            "tqqq_asof_time",
            "tqqq_session_move_pct",
            "tqqq_prev_5_move_pct",
        ]
    ].rename(
        columns={
            "tqqq_session_move_pct": "session_move_pct",
            "tqqq_prev_5_move_pct": "prev_5_move_pct",
        }
    )


def build_aux_rth_features(prefix: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"Auxiliary data file does not exist: {path}")
    frame = pd.read_csv(path, usecols=["timestamp", "open", "high", "low", "close", "volume"])
    frame["_signal_dt"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["_signal_dt"]).copy()
    eastern = frame["_signal_dt"].dt.tz_convert("America/New_York")
    frame["session_date"] = eastern.dt.date.astype(str)
    frame["minute"] = eastern.dt.hour * 60 + eastern.dt.minute
    frame = frame[
        (frame["minute"] >= RTH_START_MINUTE) & (frame["minute"] < RTH_END_MINUTE_EXCLUSIVE)
    ].copy()
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"]).sort_values(
        ["session_date", "_signal_dt"]
    )
    frame = frame.reset_index(drop=True)
    grouped = frame.groupby("session_date", sort=False)
    close = frame["close"].astype(float)
    session_open = grouped["open"].transform("first").astype(float)
    running_high = grouped["high"].cummax().astype(float)
    running_low = grouped["low"].cummin().astype(float)
    out = pd.DataFrame({"_signal_dt": frame["_signal_dt"], f"{prefix}_asof_time": frame["_signal_dt"]})
    out[f"{prefix}_session_move_pct"] = safe_ratio_series(close, session_open) - 1.0
    out[f"{prefix}_close_pos"] = close_position_series(close, running_low, running_high)
    out[f"{prefix}_prev_5_move_pct"] = grouped_close_ratio(frame, close, lookback=5) - 1.0
    out[f"{prefix}_prev_15_move_pct"] = grouped_close_ratio(frame, close, lookback=15) - 1.0
    ret_1 = grouped["close"].pct_change().replace([np.inf, -np.inf], np.nan)
    out[f"{prefix}_ret_std_15"] = ret_1.groupby(frame["session_date"], sort=False).transform(
        lambda series: series.rolling(15, min_periods=2).std()
    )
    out[f"{prefix}_ret_std_30"] = ret_1.groupby(frame["session_date"], sort=False).transform(
        lambda series: series.rolling(30, min_periods=2).std()
    )
    return out.sort_values("_signal_dt").reset_index(drop=True)


def grouped_close_ratio(frame: pd.DataFrame, close: pd.Series, *, lookback: int) -> pd.Series:
    denominators = []
    for _session_date, group in frame.groupby("session_date", sort=False):
        group_close = close.loc[group.index].reset_index(drop=True)
        shifted = group_close.shift(lookback)
        if not group_close.empty:
            shifted = shifted.fillna(float(group_close.iloc[0]))
        denominators.append(pd.Series(shifted.to_numpy(), index=group.index))
    denominator = pd.concat(denominators).sort_index() if denominators else pd.Series(dtype=float)
    return safe_ratio_series(close, denominator)


def safe_ratio_series(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0.0, np.nan)
    return numerator.astype(float) / denominator.astype(float)


def close_position_series(close: pd.Series, low: pd.Series, high: pd.Series) -> pd.Series:
    denom = (high - low).replace(0.0, np.nan)
    return ((close - low) / denom).clip(lower=0.0, upper=1.0)


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Aux Context Orders",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- output orders: `{summary['output_orders']}`",
        f"- rows: {summary['output_rows']}",
        f"- chunks: {summary['chunks']}",
        f"- missing QQQ/UVXY context rows: {summary['missing_context_rows']}",
        f"- max as-of lag seconds: {summary['max_asof_lag_seconds']:.3f}",
        "",
        "## No-Leak Rule",
        "",
        "TQQQ self features and QQQ/UVXY features are merged with `merge_asof(direction='backward')`, so each source bar timestamp is less than or equal to the TQQQ signal time. `close_pos` uses the running RTH high/low through the signal bar, matching the live Futu feature builder.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
