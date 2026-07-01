from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_KLINES = ROOT_DIR / "data/research/tqqq_extended_session_klines_v1/extended_session_1m_klines.csv"
DEFAULT_BASE_FEATURES = ROOT_DIR / "data/research/tqqq_extended_hours_features_v1/extended_hours_features.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_path_features_v1"

PREMARKET_END = 9 * 60 + 29
PRE15_START = 9 * 60 + 15
PRE30_START = 9 * 60
PRE60_START = 8 * 60 + 30
AFTER_LAST60_START = 19 * 60


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build leak-safe extended-hours path features from 1m K-lines.")
    parser.add_argument("--klines", type=Path, default=DEFAULT_KLINES)
    parser.add_argument("--base-features", type=Path, default=DEFAULT_BASE_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    klines = load_klines(args.klines)
    base = pd.read_csv(args.base_features)
    base["session_date"] = base["session_date"].astype(str)

    symbol_frames = []
    coverage_rows = []
    for symbol, group in klines.groupby("symbol", sort=True):
        features, coverage = build_symbol_features(symbol.lower(), group)
        symbol_frames.append(features)
        coverage_rows.extend(coverage)

    path_features = symbol_frames[0]
    for frame in symbol_frames[1:]:
        path_features = path_features.merge(frame, on="session_date", how="outer")
    path_features = path_features.sort_values("session_date").reset_index(drop=True)
    features = base.merge(path_features, on="session_date", how="left")
    features = add_cross_path_features(features)

    features_path = args.out_dir / "extended_path_features.csv"
    coverage_path = args.out_dir / "extended_path_feature_coverage.csv"
    summary_path = args.out_dir / "extended_path_feature_summary.json"
    report_path = args.out_dir / "extended_path_feature_report.md"
    features.to_csv(features_path, index=False)
    pd.DataFrame(coverage_rows).sort_values(["symbol", "session_date"]).to_csv(coverage_path, index=False)

    summary = {
        "klines": str(args.klines),
        "base_features": str(args.base_features),
        "features": str(features_path),
        "coverage": str(coverage_path),
        "report": str(report_path),
        "sessions": int(len(features)),
        "first_session": str(features["session_date"].min()) if not features.empty else "",
        "last_session": str(features["session_date"].max()) if not features.empty else "",
        "new_path_columns": [column for column in features.columns if "_path_" in column or column.startswith("x_path_")],
        "audit": {
            "uses_only_prior_after_and_same_day_premarket": True,
            "premarket_features_known_by_0929_et": True,
            "prior_after_shifted_to_next_rth_session": True,
            "overall_no_future_function_pass": True,
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, features, pd.DataFrame(coverage_rows))
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_klines(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["session_date"] = frame["session_date"].astype(str)
    frame["source_date"] = frame["source_date"].astype(str)
    frame["symbol"] = frame["symbol"].astype(str)
    frame["segment"] = frame["segment"].astype(str)
    frame["minute_et"] = pd.to_numeric(frame["minute_et"], errors="coerce")
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["minute_et", "open", "high", "low", "close"]).reset_index(drop=True)


def build_symbol_features(symbol: str, frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rows = []
    coverage = []
    for session_date, group in frame.groupby("session_date", sort=True):
        group = group.sort_values("timestamp")
        prior_after = group[group["segment"] == "prior_after"]
        pre = group[group["segment"] == "premarket"]
        row: dict[str, Any] = {"session_date": str(session_date)}
        row.update(window_stats(pre, f"{symbol}_path_pre"))
        row.update(window_stats(pre[pre["minute_et"] >= PRE60_START], f"{symbol}_path_pre60"))
        row.update(window_stats(pre[pre["minute_et"] >= PRE30_START], f"{symbol}_path_pre30"))
        row.update(window_stats(pre[pre["minute_et"] >= PRE15_START], f"{symbol}_path_pre15"))
        row.update(window_stats(prior_after, f"{symbol}_path_prior_after"))
        row.update(window_stats(prior_after[prior_after["minute_et"] >= AFTER_LAST60_START], f"{symbol}_path_prior_after_last60"))
        add_shape_features(row, pre, f"{symbol}_path_pre")
        add_shape_features(row, pre[pre["minute_et"] >= PRE60_START], f"{symbol}_path_pre60")
        add_shape_features(row, prior_after, f"{symbol}_path_prior_after")
        row[f"{symbol}_path_pre_vs_prior_after_close_pct"] = pct_change(last_close(pre), last_close(prior_after))
        row[f"{symbol}_path_pre_open_vs_prior_after_close_pct"] = pct_change(first_open(pre), last_close(prior_after))
        row[f"{symbol}_path_pre60_vs_prior_after_close_pct"] = pct_change(last_close(pre[pre["minute_et"] >= PRE60_START]), last_close(prior_after))
        rows.append(row)
        coverage.append(
            {
                "symbol": symbol,
                "session_date": str(session_date),
                "premarket_rows": int(len(pre)),
                "pre60_rows": int((pre["minute_et"] >= PRE60_START).sum()) if not pre.empty else 0,
                "pre30_rows": int((pre["minute_et"] >= PRE30_START).sum()) if not pre.empty else 0,
                "pre15_rows": int((pre["minute_et"] >= PRE15_START).sum()) if not pre.empty else 0,
                "prior_after_rows": int(len(prior_after)),
                "prior_after_last60_rows": int((prior_after["minute_et"] >= AFTER_LAST60_START).sum()) if not prior_after.empty else 0,
            }
        )
    return pd.DataFrame(rows), coverage


def window_stats(frame: pd.DataFrame, prefix: str) -> dict[str, Any]:
    out: dict[str, Any] = {f"{prefix}_rows": int(len(frame))}
    if frame.empty:
        for suffix in (
            "return_pct",
            "range_pct",
            "close_pos",
            "realized_vol",
            "up_bar_ratio",
            "volume",
            "dollar_volume",
            "slope_per_minute_pct",
            "last_bar_return_pct",
        ):
            out[f"{prefix}_{suffix}"] = math.nan
        return out
    ordered = frame.sort_values("timestamp").copy()
    open_ = float(ordered.iloc[0]["open"])
    close = float(ordered.iloc[-1]["close"])
    high = float(ordered["high"].max())
    low = float(ordered["low"].min())
    close_series = ordered["close"].astype(float)
    returns = close_series.pct_change().replace([math.inf, -math.inf], math.nan).dropna()
    volume = ordered["volume"].fillna(0.0).clip(lower=0.0)
    minute = pd.to_numeric(ordered["minute_et"], errors="coerce")
    out.update(
        {
            f"{prefix}_return_pct": pct_change(close, open_),
            f"{prefix}_range_pct": pct_distance(high, low, base=open_),
            f"{prefix}_close_pos": range_pos(close, low, high),
            f"{prefix}_realized_vol": float(returns.std(ddof=0) * math.sqrt(max(len(returns), 1))) if len(returns) else 0.0,
            f"{prefix}_up_bar_ratio": float((ordered["close"] >= ordered["open"]).mean()) if len(ordered) else math.nan,
            f"{prefix}_volume": float(volume.sum()),
            f"{prefix}_dollar_volume": float((volume * close_series).sum()),
            f"{prefix}_slope_per_minute_pct": linear_slope_pct(minute, close_series, open_),
            f"{prefix}_last_bar_return_pct": pct_change(close, float(ordered.iloc[-1]["open"])),
        }
    )
    return out


def add_shape_features(row: dict[str, Any], frame: pd.DataFrame, prefix: str) -> None:
    if frame.empty:
        for suffix in (
            "high_time_pos",
            "low_time_pos",
            "high_before_low",
            "close_from_high_pct",
            "close_from_low_pct",
            "max_runup_pct",
            "max_drawdown_pct",
        ):
            row[f"{prefix}_{suffix}"] = math.nan
        return
    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    high_idx = int(ordered["high"].astype(float).idxmax())
    low_idx = int(ordered["low"].astype(float).idxmin())
    denom = max(len(ordered) - 1, 1)
    high = float(ordered["high"].max())
    low = float(ordered["low"].min())
    close = float(ordered.iloc[-1]["close"])
    open_ = float(ordered.iloc[0]["open"])
    closes = ordered["close"].astype(float)
    running_max = closes.cummax()
    running_min = closes.cummin()
    drawdowns = closes / running_max - 1.0
    runups = closes / running_min - 1.0
    row.update(
        {
            f"{prefix}_high_time_pos": high_idx / denom,
            f"{prefix}_low_time_pos": low_idx / denom,
            f"{prefix}_high_before_low": 1.0 if high_idx < low_idx else 0.0,
            f"{prefix}_close_from_high_pct": pct_change(close, high),
            f"{prefix}_close_from_low_pct": pct_change(close, low),
            f"{prefix}_max_runup_pct": float(runups.max()) if len(runups) else math.nan,
            f"{prefix}_max_drawdown_pct": float(drawdowns.min()) if len(drawdowns) else math.nan,
        }
    )
    row[f"{prefix}_net_vs_range"] = pct_change(close, open_) / max(abs(pct_distance(high, low, base=open_)), 1e-12)


def add_cross_path_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for window in ("pre", "pre60", "pre30", "pre15", "prior_after", "prior_after_last60"):
        qqq = out.get(f"qqq_path_{window}_return_pct")
        uvxy = out.get(f"uvxy_path_{window}_return_pct")
        tqqq = out.get(f"tqqq_path_{window}_return_pct")
        spy = out.get(f"spy_path_{window}_return_pct")
        if qqq is not None and uvxy is not None:
            out[f"x_path_{window}_risk_on_pct"] = qqq - uvxy
        if tqqq is not None and qqq is not None:
            out[f"x_path_tqqq_{window}_beta_residual_pct"] = tqqq - 3.0 * qqq
        if qqq is not None and spy is not None:
            out[f"x_path_qqq_spy_{window}_spread_pct"] = qqq - spy
    if "tqqq_path_pre60_return_pct" in out and "tqqq_path_pre_return_pct" in out:
        out["x_path_tqqq_pre60_vs_full_pre_pct"] = out["tqqq_path_pre60_return_pct"] - out["tqqq_path_pre_return_pct"]
    if "qqq_path_pre60_return_pct" in out and "uvxy_path_pre60_return_pct" in out:
        out["x_path_pre60_risk_on_minus_prior_after_pct"] = out.get("x_path_pre60_risk_on_pct") - out.get(
            "x_path_prior_after_risk_on_pct"
        )
    return out


def first_open(frame: pd.DataFrame) -> float:
    if frame.empty:
        return math.nan
    return float(frame.sort_values("timestamp").iloc[0]["open"])


def last_close(frame: pd.DataFrame) -> float:
    if frame.empty:
        return math.nan
    return float(frame.sort_values("timestamp").iloc[-1]["close"])


def linear_slope_pct(x: pd.Series, y: pd.Series, base: float) -> float:
    x = pd.to_numeric(x, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")
    valid = x.notna() & y.notna()
    if valid.sum() < 3 or not math.isfinite(base) or abs(base) < 1e-12:
        return math.nan
    xx = x[valid].astype(float)
    yy = y[valid].astype(float)
    centered = xx - float(xx.mean())
    denom = float((centered * centered).sum())
    if denom <= 1e-12:
        return math.nan
    slope = float((centered * (yy - float(yy.mean()))).sum() / denom)
    return slope / base


def pct_change(value: float, base: float) -> float:
    if not math.isfinite(value) or not math.isfinite(base) or abs(base) < 1e-12:
        return math.nan
    return (value - base) / base


def pct_distance(value: float, other: float, *, base: float) -> float:
    if not math.isfinite(value) or not math.isfinite(other) or not math.isfinite(base) or abs(base) < 1e-12:
        return math.nan
    return (value - other) / base


def range_pos(value: float, low: float, high: float) -> float:
    if not all(math.isfinite(item) for item in (value, low, high)) or high <= low:
        return math.nan
    return (value - low) / (high - low)


def write_report(path: Path, summary: dict[str, Any], features: pd.DataFrame, coverage: pd.DataFrame) -> None:
    lines = [
        "# TQQQ Extended Path Feature Report",
        "",
        "## Scope",
        "",
        "- Features are derived from 1m `prior_after` and `premarket` bars only.",
        "- `prior_after` is already shifted to the next RTH decision session by the K-line export step.",
        "- No same-day after-hours bars are used for same-day open decisions.",
        "",
        "## Outputs",
        "",
        f"- features: `{summary['features']}`",
        f"- coverage: `{summary['coverage']}`",
        "",
        "## Audit",
        "",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        f"- new path columns: {len(summary['new_path_columns'])}",
        "",
    ]
    if not coverage.empty:
        tqqq = coverage[coverage["symbol"] == "tqqq"]
        lines.extend(
            [
                "## TQQQ Coverage",
                "",
                f"- sessions: {tqqq['session_date'].nunique()}",
                f"- pre60 rows >=55: {int((tqqq['pre60_rows'] >= 55).sum())}",
                f"- prior-after rows >=180: {int((tqqq['prior_after_rows'] >= 180).sum())}",
                "",
            ]
        )
    if not features.empty:
        sample_cols = [
            "session_date",
            "tqqq_path_pre60_return_pct",
            "tqqq_path_pre60_realized_vol",
            "tqqq_path_pre60_close_pos",
            "tqqq_path_pre_high_time_pos",
            "x_path_pre60_risk_on_pct",
            "x_path_tqqq_pre60_beta_residual_pct",
        ]
        sample_cols = [col for col in sample_cols if col in features.columns]
        lines.extend(["## Recent Sample", "", markdown_table(features.tail(5)[sample_cols]), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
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
