from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_limit_entry_patient_prev15_gate_20260628_v1"
    / "top1_floor055_off4_timeout2_fill5c_exitadv5c_review_input.csv"
)
DEFAULT_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_limit_entry_prev15_extended_regime_diagnostics_20260628_v1"
)

DEFAULT_FEATURE_COLUMNS = (
    "tqqq_path_pre60_realized_vol",
    "qqq_path_pre60_realized_vol",
    "spy_path_pre60_realized_vol",
    "tqqq_path_pre60_range_pct",
    "qqq_path_pre60_range_pct",
    "tqqq_path_prior_after_realized_vol",
    "qqq_path_prior_after_realized_vol",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose how extended-hours regimes map to the fast-resolution "
            "single-limit candidate. This is not a trading-rule selector."
        )
    )
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--split-date", default="2025-10-27")
    parser.add_argument("--recent-start", default="2026-05-27")
    parser.add_argument("--feature-columns", default=",".join(DEFAULT_FEATURE_COLUMNS))
    parser.add_argument("--low-quantile", type=float, default=0.35)
    parser.add_argument("--high-quantile", type=float, default=0.65)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    feature_columns = parse_csv(args.feature_columns)
    split_date = date.fromisoformat(args.split_date)
    recent_start = date.fromisoformat(args.recent_start)

    trades = load_trades(args.trades)
    features = load_features(args.features, feature_columns)
    thresholds = build_thresholds(
        features,
        feature_columns,
        split_date=split_date,
        low_quantile=args.low_quantile,
        high_quantile=args.high_quantile,
    )
    merged = attach_features_and_buckets(trades, features, thresholds)
    rows = build_bucket_summary(merged, feature_columns, split_date=split_date, recent_start=recent_start)

    merged_path = args.out_dir / "fast_resolution_extended_regime_trades.csv"
    threshold_path = args.out_dir / "fast_resolution_extended_regime_thresholds.csv"
    summary_csv = args.out_dir / "fast_resolution_extended_regime_bucket_summary.csv"
    summary_json = args.out_dir / "fast_resolution_extended_regime_summary.json"
    report_path = args.out_dir / "fast_resolution_extended_regime_report.md"

    merged.to_csv(merged_path, index=False)
    pd.DataFrame(thresholds).to_csv(threshold_path, index=False)
    pd.DataFrame(rows).to_csv(summary_csv, index=False)

    summary = {
        "trades": str(args.trades),
        "features": str(args.features),
        "out_dir": str(args.out_dir),
        "split_date": args.split_date,
        "recent_start": args.recent_start,
        "feature_columns": feature_columns,
        "low_quantile": args.low_quantile,
        "high_quantile": args.high_quantile,
        "source_trades": int(len(trades)),
        "merged_trades": int(len(merged)),
        "audit": {
            "thresholds_from_pre_split_sessions": True,
            "diagnostic_only_not_a_trading_rule": True,
            "extended_features_known_before_open": True,
            "no_future_function_added": True,
        },
        "top_validation_rows": top_rows(rows, scope="validation"),
        "top_recent_rows": top_rows(rows, scope="recent"),
        "outputs": {
            "merged_trades": str(merged_path),
            "thresholds": str(threshold_path),
            "bucket_summary": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, thresholds, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def parse_csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def load_trades(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame["session_dt"] = pd.to_datetime(frame["session_date"]).dt.date
    frame["net_pnl"] = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    frame["gross_per_share"] = pd.to_numeric(frame.get("gross_per_share"), errors="coerce")
    frame["shares"] = pd.to_numeric(frame.get("shares"), errors="coerce")
    return frame.sort_values(["session_date", "entry_time"]).reset_index(drop=True)


def load_features(path: Path, feature_columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise RuntimeError(f"Feature columns missing from {path}: {missing}")
    keep = ["session_date", *feature_columns]
    out = frame[keep].copy()
    for column in feature_columns:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out["session_dt"] = pd.to_datetime(out["session_date"]).dt.date
    return out


def build_thresholds(
    features: pd.DataFrame,
    feature_columns: list[str],
    *,
    split_date: date,
    low_quantile: float,
    high_quantile: float,
) -> list[dict[str, Any]]:
    train = features[features["session_dt"] < split_date].copy()
    rows: list[dict[str, Any]] = []
    for column in feature_columns:
        valid = train[column].replace([math.inf, -math.inf], pd.NA).dropna()
        if valid.empty:
            raise RuntimeError(f"No pre-split values for feature: {column}")
        rows.append(
            {
                "feature": column,
                "train_sessions": int(len(valid)),
                "low_quantile": low_quantile,
                "high_quantile": high_quantile,
                "low_threshold": float(valid.quantile(low_quantile)),
                "high_threshold": float(valid.quantile(high_quantile)),
            }
        )
    return rows


def attach_features_and_buckets(
    trades: pd.DataFrame,
    features: pd.DataFrame,
    thresholds: list[dict[str, Any]],
) -> pd.DataFrame:
    out = trades.merge(features.drop(columns=["session_dt"]), on="session_date", how="left")
    for row in thresholds:
        feature = str(row["feature"])
        low = float(row["low_threshold"])
        high = float(row["high_threshold"])
        out[f"{feature}_bucket"] = out[feature].map(lambda value: bucket_value(value, low, high))
    return out


def bucket_value(value: Any, low: float, high: float) -> str:
    if pd.isna(value):
        return "missing"
    value = float(value)
    if value <= low:
        return "low"
    if value >= high:
        return "high"
    return "mid"


def build_bucket_summary(
    frame: pd.DataFrame,
    feature_columns: list[str],
    *,
    split_date: date,
    recent_start: date,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scopes = {
        "all": frame,
        "train": frame[frame["session_dt"] < split_date],
        "validation": frame[frame["session_dt"] >= split_date],
        "recent": frame[frame["session_dt"] >= recent_start],
    }
    for feature in feature_columns:
        bucket_col = f"{feature}_bucket"
        for scope, scoped in scopes.items():
            for bucket in ("low", "mid", "high", "missing"):
                sample = scoped[scoped[bucket_col].eq(bucket)].copy()
                if sample.empty:
                    continue
                rows.append(summarize_sample(sample, feature=feature, bucket=bucket, scope=scope))
    rows.sort(key=lambda row: (row["feature"], row["scope"], row["bucket"]))
    return rows


def summarize_sample(sample: pd.DataFrame, *, feature: str, bucket: str, scope: str) -> dict[str, Any]:
    net = pd.to_numeric(sample["net_pnl"], errors="coerce").fillna(0.0)
    wins = net > 0
    day_net = sample.groupby("session_date", sort=True)["net_pnl"].sum()
    outcomes = sample.get("outcome", pd.Series([""] * len(sample))).astype(str)
    return {
        "feature": feature,
        "bucket": bucket,
        "scope": scope,
        "trades": int(len(sample)),
        "win_rate": float(wins.mean()),
        "total_net_pnl": float(net.sum()),
        "avg_net_pnl": float(net.mean()),
        "max_drawdown": float(max_drawdown(net.tolist())),
        "worst_day_net_pnl": float(day_net.min()) if len(day_net) else 0.0,
        "target_exit_pct": float(outcomes.eq("target").mean()),
        "stop_exit_pct": float(outcomes.eq("stop").mean()),
        "time_exit_pct": float(outcomes.eq("time_exit").mean()),
        "avg_feature_value": float(pd.to_numeric(sample[feature], errors="coerce").mean()),
    }


def max_drawdown(values: list[float]) -> float:
    cumulative = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        cumulative += float(value)
        peak = max(peak, cumulative)
        worst = min(worst, cumulative - peak)
    return worst


def top_rows(rows: list[dict[str, Any]], *, scope: str, limit: int = 20) -> list[dict[str, Any]]:
    scoped = [row for row in rows if row["scope"] == scope and row["trades"] >= 5]
    scoped.sort(key=lambda row: (row["win_rate"], row["total_net_pnl"], row["trades"]), reverse=True)
    return scoped[:limit]


def write_report(
    path: Path,
    summary: dict[str, Any],
    thresholds: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> None:
    validation = [row for row in rows if row["scope"] == "validation" and row["trades"] >= 5]
    recent = [row for row in rows if row["scope"] == "recent" and row["trades"] >= 3]
    validation.sort(key=lambda row: (row["total_net_pnl"], row["win_rate"]), reverse=True)
    recent.sort(key=lambda row: (row["total_net_pnl"], row["win_rate"]), reverse=True)

    lines = [
        "# TQQQ Fast-Resolution Extended-Regime Diagnostics",
        "",
        "## Conclusion",
        "",
        "This is a diagnostic layer for the fast-resolution single-limit candidate, not a trading-rule selector.",
        "Thresholds are computed from pre-split sessions and then applied to train, validation, and recent trades.",
        "",
        "## Audit",
        "",
    ]
    for key, value in summary["audit"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "## Thresholds",
            "",
            "| feature | train sessions | low threshold | high threshold |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in thresholds:
        lines.append(
            f"| `{row['feature']}` | {row['train_sessions']} | {row['low_threshold']:.6f} | {row['high_threshold']:.6f} |"
        )
    lines.extend(["", "## Validation Bucket Rows", "", bucket_table(validation[:20])])
    lines.extend(["", "## Recent Bucket Rows", "", bucket_table(recent[:20])])
    lines.extend(
        [
            "",
            "## Files",
            "",
        ]
    )
    for label, output in summary["outputs"].items():
        lines.append(f"- {label}: `{output}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def bucket_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| feature | bucket | trades | win | net | max DD | stop% | target% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['feature']}` | `{row['bucket']}` | {row['trades']} | "
            f"{row['win_rate']:.1%} | `${row['total_net_pnl']:,.2f}` | "
            f"`${row['max_drawdown']:,.2f}` | {row['stop_exit_pct']:.1%} | {row['target_exit_pct']:.1%} |"
        )
    return "\n".join(lines)


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
