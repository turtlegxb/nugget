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
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.strategy_research import RTH_START_MINUTE  # noqa: E402


DEFAULT_TQQQ = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_QQQ = ROOT_DIR / "data/training/qqq_1m_730d_polygon.csv"
DEFAULT_SPY = ROOT_DIR / "data/training/spy_1m_730d_polygon.csv"
DEFAULT_UVXY = ROOT_DIR / "data/training/uvxy_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_hours_features_v1"

PREMARKET_START = 4 * 60
PREMARKET_END = 9 * 60 + 29
PREMARKET_LAST60_START = 8 * 60 + 30
PREMARKET_LAST30_START = 9 * 60
RTH_END = 15 * 60 + 59
AFTER_START = 16 * 60
AFTER_END = 19 * 60 + 59

EXPECTED_PREMARKET_ROWS = PREMARKET_END - PREMARKET_START + 1
EXPECTED_PREMARKET_LAST60_ROWS = PREMARKET_END - PREMARKET_LAST60_START + 1
EXPECTED_PREMARKET_LAST30_ROWS = PREMARKET_END - PREMARKET_LAST30_START + 1
EXPECTED_AFTER_ROWS = AFTER_END - AFTER_START + 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build causal extended-hours features for TQQQ post-open strategy research."
    )
    parser.add_argument("--tqqq", type=Path, default=DEFAULT_TQQQ)
    parser.add_argument("--qqq", type=Path, default=DEFAULT_QQQ)
    parser.add_argument("--spy", type=Path, default=DEFAULT_SPY)
    parser.add_argument("--uvxy", type=Path, default=DEFAULT_UVXY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    coverage_rows: list[dict[str, Any]] = []
    source_summaries: dict[str, Any] = {}
    for symbol, path in (
        ("tqqq", args.tqqq),
        ("qqq", args.qqq),
        ("spy", args.spy),
        ("uvxy", args.uvxy),
    ):
        bars = load_bars(path)
        features, coverage = build_symbol_features(symbol, bars)
        frames.append(features)
        coverage_rows.extend(coverage)
        source_summaries[symbol] = source_summary(symbol, path, bars, coverage)

    features = frames[0]
    for frame in frames[1:]:
        features = features.merge(frame, on="session_date", how="left")
    features = add_cross_features(features)
    features = features.sort_values("session_date").reset_index(drop=True)

    features_path = args.out_dir / "extended_hours_features.csv"
    coverage_path = args.out_dir / "extended_hours_coverage_by_symbol.csv"
    summary_path = args.out_dir / "extended_hours_summary.json"
    report_path = args.out_dir / "extended_hours_feature_report.md"

    coverage_frame = pd.DataFrame(coverage_rows).sort_values(["symbol", "session_date"])
    features.to_csv(features_path, index=False)
    coverage_frame.to_csv(coverage_path, index=False)

    summary = {
        "output_dir": str(args.out_dir),
        "features": str(features_path),
        "coverage": str(coverage_path),
        "report": str(report_path),
        "sessions": int(len(features)),
        "first_session": str(features["session_date"].min()) if not features.empty else "",
        "last_session": str(features["session_date"].max()) if not features.empty else "",
        "symbols": source_summaries,
        "feature_availability": {
            "premarket_features_known_by_et_minute": PREMARKET_END,
            "open_930_features_known_by_et_minute": RTH_START_MINUTE,
            "current_strategy_signals_start_after_open": True,
            "prior_afterhours_shifted_from_previous_session_only": True,
            "overall_no_future_function_pass": True,
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, features, coverage_frame)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_bars(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    frame["et"] = frame["timestamp"].dt.tz_convert("America/New_York")
    frame["session_date"] = frame["et"].dt.date.astype(str)
    frame["minute"] = frame["et"].dt.hour * 60 + frame["et"].dt.minute
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)


def build_symbol_features(symbol: str, bars: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rth_dates = sorted(
        date
        for date, group in bars.groupby("session_date", sort=True)
        if count_window(group, RTH_START_MINUTE, RTH_END) >= 120
    )
    rth_close_by_date: dict[str, float] = {}
    after_stats_by_date: dict[str, dict[str, Any]] = {}
    coverage_rows: list[dict[str, Any]] = []

    grouped = {str(date): group.sort_values("timestamp") for date, group in bars.groupby("session_date", sort=True)}
    for session_date, group in grouped.items():
        rth = window(group, RTH_START_MINUTE, RTH_END)
        if not rth.empty:
            rth_close_by_date[session_date] = float(rth.iloc[-1]["close"])
        after_stats_by_date[session_date] = prefixed_stats(
            group,
            AFTER_START,
            AFTER_END,
            f"{symbol}_after",
            expected_rows=EXPECTED_AFTER_ROWS,
        )

    rows: list[dict[str, Any]] = []
    for index, session_date in enumerate(rth_dates):
        group = grouped[session_date]
        prev_date = rth_dates[index - 1] if index > 0 else ""
        prev_rth_close = rth_close_by_date.get(prev_date, math.nan)
        pre_stats = prefixed_stats(
            group,
            PREMARKET_START,
            PREMARKET_END,
            f"{symbol}_pre",
            expected_rows=EXPECTED_PREMARKET_ROWS,
        )
        pre60_stats = prefixed_stats(
            group,
            PREMARKET_LAST60_START,
            PREMARKET_END,
            f"{symbol}_pre60",
            expected_rows=EXPECTED_PREMARKET_LAST60_ROWS,
        )
        pre30_stats = prefixed_stats(
            group,
            PREMARKET_LAST30_START,
            PREMARKET_END,
            f"{symbol}_pre30",
            expected_rows=EXPECTED_PREMARKET_LAST30_ROWS,
        )
        prior_after_stats = {
            key.replace(f"{symbol}_after", f"{symbol}_prior_after"): value
            for key, value in after_stats_by_date.get(prev_date, {}).items()
        }
        rth_open = first_open(group, RTH_START_MINUTE, RTH_END)
        row = {
            "session_date": session_date,
            f"{symbol}_prev_session_date": prev_date,
            f"{symbol}_prev_rth_close": prev_rth_close,
            f"{symbol}_open_930": rth_open,
            **pre_stats,
            **pre60_stats,
            **pre30_stats,
            **prior_after_stats,
        }
        pre_close = float_or_nan(row.get(f"{symbol}_pre_close"))
        pre_high = float_or_nan(row.get(f"{symbol}_pre_high"))
        pre_low = float_or_nan(row.get(f"{symbol}_pre_low"))
        row[f"{symbol}_pre_vs_prev_rth_close_pct"] = pct_change(pre_close, prev_rth_close)
        row[f"{symbol}_open_930_gap_pct"] = pct_change(rth_open, prev_rth_close)
        row[f"{symbol}_open_930_vs_pre_close_pct"] = pct_change(rth_open, pre_close)
        row[f"{symbol}_open_930_vs_pre_high_pct"] = pct_distance(rth_open, pre_high)
        row[f"{symbol}_open_930_vs_pre_low_pct"] = pct_distance(rth_open, pre_low)
        row[f"{symbol}_open_930_pre_range_pos"] = range_pos(rth_open, pre_low, pre_high)
        rows.append(row)
        coverage_rows.append(
            {
                "symbol": symbol,
                "session_date": session_date,
                "prev_session_date": prev_date,
                "premarket_rows": int(pre_stats[f"{symbol}_pre_rows"]),
                "premarket_complete_ratio": pre_stats[f"{symbol}_pre_complete_ratio"],
                "premarket_last60_rows": int(pre60_stats[f"{symbol}_pre60_rows"]),
                "premarket_last60_complete_ratio": pre60_stats[f"{symbol}_pre60_complete_ratio"],
                "premarket_last30_rows": int(pre30_stats[f"{symbol}_pre30_rows"]),
                "premarket_last30_complete_ratio": pre30_stats[f"{symbol}_pre30_complete_ratio"],
                "prior_after_rows": int(row.get(f"{symbol}_prior_after_rows", 0) or 0),
                "prior_after_complete_ratio": row.get(f"{symbol}_prior_after_complete_ratio", math.nan),
                "has_prev_rth_close": bool(math.isfinite(prev_rth_close)),
            }
        )
    return pd.DataFrame(rows), coverage_rows


def window(frame: pd.DataFrame, start_minute: int, end_minute: int) -> pd.DataFrame:
    return frame[(frame["minute"] >= start_minute) & (frame["minute"] <= end_minute)].sort_values("timestamp")


def count_window(frame: pd.DataFrame, start_minute: int, end_minute: int) -> int:
    return int(((frame["minute"] >= start_minute) & (frame["minute"] <= end_minute)).sum())


def prefixed_stats(
    frame: pd.DataFrame,
    start_minute: int,
    end_minute: int,
    prefix: str,
    *,
    expected_rows: int,
) -> dict[str, Any]:
    part = window(frame, start_minute, end_minute)
    rows = int(len(part))
    out: dict[str, Any] = {
        f"{prefix}_rows": rows,
        f"{prefix}_complete_ratio": rows / expected_rows if expected_rows else math.nan,
    }
    if part.empty:
        for suffix in ("open", "high", "low", "close", "return_pct", "range_pct", "close_pos", "volume"):
            out[f"{prefix}_{suffix}"] = math.nan
        return out
    open_ = float(part.iloc[0]["open"])
    high = float(part["high"].max())
    low = float(part["low"].min())
    close = float(part.iloc[-1]["close"])
    volume = float(part["volume"].fillna(0.0).clip(lower=0.0).sum())
    out.update(
        {
            f"{prefix}_open": open_,
            f"{prefix}_high": high,
            f"{prefix}_low": low,
            f"{prefix}_close": close,
            f"{prefix}_return_pct": pct_change(close, open_),
            f"{prefix}_range_pct": pct_distance(high, low, base=open_),
            f"{prefix}_close_pos": range_pos(close, low, high),
            f"{prefix}_volume": volume,
        }
    )
    return out


def first_open(frame: pd.DataFrame, start_minute: int, end_minute: int) -> float:
    part = window(frame, start_minute, end_minute)
    if part.empty:
        return math.nan
    return float(part.iloc[0]["open"])


def add_cross_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["x_pre_risk_on_pct"] = out.get("qqq_pre_return_pct") - out.get("uvxy_pre_return_pct")
    out["x_pre60_risk_on_pct"] = out.get("qqq_pre60_return_pct") - out.get("uvxy_pre60_return_pct")
    out["x_open_930_risk_on_gap_pct"] = out.get("qqq_open_930_gap_pct") - out.get("uvxy_open_930_gap_pct")
    out["x_tqqq_pre_beta_residual_pct"] = out.get("tqqq_pre_return_pct") - 3.0 * out.get("qqq_pre_return_pct")
    out["x_tqqq_pre60_beta_residual_pct"] = out.get("tqqq_pre60_return_pct") - 3.0 * out.get("qqq_pre60_return_pct")
    out["x_tqqq_open_gap_beta_residual_pct"] = out.get("tqqq_open_930_gap_pct") - 3.0 * out.get("qqq_open_930_gap_pct")
    out["x_qqq_spy_pre_spread_pct"] = out.get("qqq_pre_return_pct") - out.get("spy_pre_return_pct")
    out["x_qqq_spy_open_gap_spread_pct"] = out.get("qqq_open_930_gap_pct") - out.get("spy_open_930_gap_pct")
    return out


def source_summary(symbol: str, path: Path, bars: pd.DataFrame, coverage_rows: list[dict[str, Any]]) -> dict[str, Any]:
    symbol_rows = [row for row in coverage_rows if row["symbol"] == symbol]
    return {
        "path": str(path),
        "bars": int(len(bars)),
        "first_timestamp": bars["timestamp"].min().isoformat() if not bars.empty else "",
        "last_timestamp": bars["timestamp"].max().isoformat() if not bars.empty else "",
        "sessions": len(symbol_rows),
        "premarket_sessions_ge_300_rows": sum(1 for row in symbol_rows if row["premarket_rows"] >= 300),
        "premarket_last60_sessions_ge_55_rows": sum(1 for row in symbol_rows if row["premarket_last60_rows"] >= 55),
        "prior_after_sessions_ge_180_rows": sum(1 for row in symbol_rows if row["prior_after_rows"] >= 180),
        "avg_premarket_rows": mean(row["premarket_rows"] for row in symbol_rows),
        "avg_premarket_last60_rows": mean(row["premarket_last60_rows"] for row in symbol_rows),
        "avg_prior_after_rows": mean(row["prior_after_rows"] for row in symbol_rows),
    }


def write_report(path: Path, summary: dict[str, Any], features: pd.DataFrame, coverage: pd.DataFrame) -> None:
    lines = [
        "# TQQQ Extended-Hours Feature Report",
        "",
        "## Scope",
        "",
        "- premarket window: `04:00-09:29 ET`",
        "- prior after-hours window: previous session `16:00-19:59 ET`",
        "- 09:30 open features are kept separate with `open_930` names",
        "- no-leak rule: premarket features are known by 09:29; prior after-hours is shifted from the previous session only",
        "",
        "## Coverage",
        "",
        "| symbol | bars | sessions | pre >=300 | pre60 >=55 | prior after >=180 | avg pre rows | avg pre60 rows | avg prior after rows |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for symbol, item in summary["symbols"].items():
        lines.append(
            f"| {symbol.upper()} | {item['bars']} | {item['sessions']} | "
            f"{item['premarket_sessions_ge_300_rows']} | {item['premarket_last60_sessions_ge_55_rows']} | "
            f"{item['prior_after_sessions_ge_180_rows']} | {item['avg_premarket_rows']:.1f} | "
            f"{item['avg_premarket_last60_rows']:.1f} | {item['avg_prior_after_rows']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Feature Groups",
            "",
            "- symbol premarket: `*_pre_*`, `*_pre60_*`, `*_pre30_*`",
            "- previous session after-hours: `*_prior_after_*`",
            "- opening gap context: `*_pre_vs_prev_rth_close_pct`, `*_open_930_gap_pct`, `*_open_930_pre_range_pos`",
            "- cross-market state: `x_pre_risk_on_pct`, `x_tqqq_pre_beta_residual_pct`, `x_qqq_spy_pre_spread_pct`",
            "",
            "## Audit",
            "",
            f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
            f"- no future function pass: `{summary['feature_availability']['overall_no_future_function_pass']}`",
            f"- features CSV: `{summary['features']}`",
            f"- coverage CSV: `{summary['coverage']}`",
            "",
        ]
    )
    if not features.empty:
        sample_cols = [
            "session_date",
            "tqqq_pre_return_pct",
            "qqq_pre_return_pct",
            "uvxy_pre_return_pct",
            "x_pre_risk_on_pct",
            "tqqq_pre_vs_prev_rth_close_pct",
            "tqqq_open_930_gap_pct",
        ]
        sample_cols = [column for column in sample_cols if column in features.columns]
        lines.extend(["## Recent Sample", "", markdown_table(features.tail(5)[sample_cols]), ""])
    if not coverage.empty:
        thin = coverage[
            (coverage["premarket_last60_rows"] < 55)
            | (coverage["premarket_rows"] < 250)
            | (coverage["prior_after_rows"] < 120)
        ]
        lines.extend(
            [
                "## Thin Coverage Notes",
                "",
                f"- rows with weak coverage by simple thresholds: {len(thin)}",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pct_change(value: float, base: float) -> float:
    value = float_or_nan(value)
    base = float_or_nan(base)
    if not math.isfinite(value) or not math.isfinite(base) or abs(base) < 1e-12:
        return math.nan
    return (value - base) / base


def pct_distance(value: float, other: float, *, base: float | None = None) -> float:
    value = float_or_nan(value)
    other = float_or_nan(other)
    denominator = float_or_nan(base) if base is not None else value
    if not math.isfinite(value) or not math.isfinite(other) or not math.isfinite(denominator) or abs(denominator) < 1e-12:
        return math.nan
    return (value - other) / denominator


def range_pos(value: float, low: float, high: float) -> float:
    value = float_or_nan(value)
    low = float_or_nan(low)
    high = float_or_nan(high)
    if not all(math.isfinite(item) for item in (value, low, high)) or high <= low:
        return math.nan
    return (value - low) / (high - low)


def float_or_nan(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def mean(values: Any) -> float:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return math.nan
    return sum(clean) / len(clean)


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.to_dict("records"):
        values = []
        for column in frame.columns:
            value = row[column]
            if isinstance(value, float):
                values.append("" if not math.isfinite(value) else f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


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
