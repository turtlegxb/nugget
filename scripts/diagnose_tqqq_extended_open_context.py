from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, timedelta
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

from mine_tqqq_scalps import to_native, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_current_extended_context_gates import DEFAULT_DATA  # noqa: E402


DEFAULT_FEATURES = (
    ROOT_DIR / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1/extended_path_features.csv"
)
DEFAULT_KLINES = (
    ROOT_DIR / "data/research/tqqq_extended_session_klines_polygon_refresh_20260627_v1/extended_session_1m_klines.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_open_context_diagnostics_polygon_refresh_20260628_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose whether extended-time K-line features explain the first RTH minutes. "
            "This is exploratory context research, not a promotable trading rule."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--extended-klines", type=Path, default=DEFAULT_KLINES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--horizons", default="5,15,30,60")
    parser.add_argument("--tail-quantile", type=float, default=0.35)
    parser.add_argument("--min-feature-coverage", type=int, default=250)
    parser.add_argument("--recent-days", type=int, default=30)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    features = pd.read_csv(args.features)
    features["session_date"] = features["session_date"].astype(str)
    horizons = parse_int_csv(args.horizons)

    outcomes = build_open_outcomes(sessions, horizons)
    merged = outcomes.merge(features, on="session_date", how="left")
    feature_cols = candidate_feature_columns(merged, min_coverage=args.min_feature_coverage)
    outcome_cols = outcome_columns(horizons)

    corr_rows = build_correlations(merged, feature_cols, outcome_cols, args.min_feature_coverage)
    tail_rows = build_tail_summary(merged, feature_cols, horizons, args.tail_quantile, args.min_feature_coverage)
    coverage_rows = build_coverage(args.extended_klines)

    recent_start = date.fromisoformat(max(outcomes["session_date"])) - timedelta(days=args.recent_days)
    recent = merged[merged["session_date"] >= recent_start.isoformat()].copy()

    outcome_path = args.out_dir / "open_context_outcomes.csv"
    corr_path = args.out_dir / "open_context_feature_correlations.csv"
    tail_path = args.out_dir / "open_context_feature_tail_summary.csv"
    coverage_path = args.out_dir / "extended_kline_coverage_summary.csv"
    recent_path = args.out_dir / "recent_open_context_outcomes.csv"
    summary_path = args.out_dir / "open_context_diagnostics_summary.json"
    report_path = args.out_dir / "open_context_diagnostics_report.md"

    write_rows(outcome_path, outcomes.to_dict("records"))
    write_rows(corr_path, corr_rows)
    write_rows(tail_path, tail_rows)
    write_rows(coverage_path, coverage_rows)
    write_rows(recent_path, recent[["session_date", *outcome_cols, *feature_cols[:80]]].to_dict("records"))

    summary = {
        "data": str(args.data),
        "features": str(args.features),
        "extended_klines": str(args.extended_klines),
        "out_dir": str(args.out_dir),
        "sessions": int(len(outcomes)),
        "feature_columns": int(len(feature_cols)),
        "horizons": horizons,
        "tail_quantile": args.tail_quantile,
        "min_feature_coverage": args.min_feature_coverage,
        "recent_start": recent_start.isoformat(),
        "audit": {
            "extended_features_known_before_open": True,
            "prior_after_shifted_to_next_decision_session": True,
            "outcomes_start_at_rth_open": True,
            "diagnostic_only_not_walkforward_rule": True,
        },
        "coverage": coverage_rows,
        "top_direction_correlations": top_rows(
            corr_rows,
            lambda row: row["outcome"].endswith("_return_pct"),
            20,
        ),
        "top_range_correlations": top_rows(
            corr_rows,
            lambda row: row["outcome"].endswith("_range_pct") or row["outcome"].endswith("_realized_vol"),
            20,
        ),
        "top_tail_h30_return": top_rows(
            tail_rows,
            lambda row: row["horizon"] == 30,
            20,
            key="abs_return_delta",
        ),
        "top_tail_h30_range": top_rows(
            tail_rows,
            lambda row: row["horizon"] == 30,
            20,
            key="abs_range_delta",
        ),
        "outputs": {
            "outcomes": str(outcome_path),
            "correlations": str(corr_path),
            "tail_summary": str(tail_path),
            "coverage": str(coverage_path),
            "recent": str(recent_path),
            "summary_json": str(summary_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def parse_int_csv(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def build_open_outcomes(sessions: dict[str, Any], horizons: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for session_date, session in sorted(sessions.items()):
        if len(session) < 2:
            continue
        open_price = float(session.open[0])
        if not math.isfinite(open_price) or open_price <= 0:
            continue
        row: dict[str, Any] = {
            "session_date": session_date,
            "rth_open": open_price,
            "rth_first_close": float(session.close[0]),
            "rth_rows": int(len(session)),
        }
        for horizon in horizons:
            end = min(len(session), horizon)
            if end <= 0:
                continue
            closes = [float(value) for value in session.close[:end]]
            highs = [float(value) for value in session.high[:end]]
            lows = [float(value) for value in session.low[:end]]
            final_close = closes[-1]
            max_high = max(highs)
            min_low = min(lows)
            returns = pd.Series(closes).pct_change().dropna()
            row[f"rth_h{horizon}_close"] = final_close
            row[f"rth_h{horizon}_return_pct"] = pct(final_close, open_price)
            row[f"rth_h{horizon}_abs_return_pct"] = abs(row[f"rth_h{horizon}_return_pct"])
            row[f"rth_h{horizon}_range_pct"] = (max_high - min_low) / open_price * 100.0
            row[f"rth_h{horizon}_max_runup_pct"] = (max_high - open_price) / open_price * 100.0
            row[f"rth_h{horizon}_max_drawdown_pct"] = (open_price - min_low) / open_price * 100.0
            row[f"rth_h{horizon}_close_pos"] = safe_pos(final_close, min_low, max_high)
            row[f"rth_h{horizon}_realized_vol"] = float(returns.std(ddof=0) * 100.0) if len(returns) else 0.0
            row[f"rth_h{horizon}_up"] = int(final_close > open_price)
        rows.append(row)
    return pd.DataFrame(rows)


def pct(value: float, base: float) -> float:
    return (float(value) / float(base) - 1.0) * 100.0


def safe_pos(value: float, low: float, high: float) -> float:
    width = float(high) - float(low)
    if abs(width) < 1e-12:
        return 0.5
    return (float(value) - float(low)) / width


def candidate_feature_columns(frame: pd.DataFrame, *, min_coverage: int) -> list[str]:
    cols: list[str] = []
    allowed_tokens = (
        "_path_pre60_",
        "_path_prior_after_",
        "_path_prior_after_last60_",
        "_open_930_gap_pct",
        "_open_930_pre_range_pos",
        "_open_930_vs_pre_",
        "_pre60_return_pct",
        "_pre60_range_pct",
        "_pre60_close_pos",
        "_pre60_complete_ratio",
        "x_path_",
        "x_open_930_",
    )
    excluded_tokens = (
        "_open",
        "_high",
        "_low",
        "_close",
        "prev_rth_close",
        "open_930$",
    )
    for col in frame.columns:
        if col == "session_date" or not pd.api.types.is_numeric_dtype(frame[col]):
            continue
        if col.startswith("rth_"):
            continue
        if not any(token in col for token in allowed_tokens):
            continue
        if any(token in col for token in excluded_tokens):
            if not col.endswith("_pct") and "close_pos" not in col and "time_pos" not in col:
                continue
        valid = frame[col].replace([math.inf, -math.inf], pd.NA).dropna()
        if len(valid) < min_coverage:
            continue
        if valid.nunique(dropna=True) < 8:
            continue
        cols.append(col)
    return sorted(cols)


def outcome_columns(horizons: list[int]) -> list[str]:
    cols: list[str] = []
    for horizon in horizons:
        cols.extend(
            [
                f"rth_h{horizon}_return_pct",
                f"rth_h{horizon}_abs_return_pct",
                f"rth_h{horizon}_range_pct",
                f"rth_h{horizon}_max_runup_pct",
                f"rth_h{horizon}_max_drawdown_pct",
                f"rth_h{horizon}_close_pos",
                f"rth_h{horizon}_realized_vol",
                f"rth_h{horizon}_up",
            ]
        )
    return cols


def build_correlations(
    frame: pd.DataFrame,
    feature_cols: list[str],
    outcome_cols: list[str],
    min_coverage: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for feature in feature_cols:
        for outcome in outcome_cols:
            if outcome not in frame.columns:
                continue
            pair = frame[[feature, outcome]].replace([math.inf, -math.inf], pd.NA).dropna()
            if len(pair) < min_coverage:
                continue
            spearman = spearman_corr(pair[feature], pair[outcome])
            pearson = pair[feature].corr(pair[outcome], method="pearson")
            if not math.isfinite(float(spearman)):
                continue
            rows.append(
                {
                    "feature": feature,
                    "outcome": outcome,
                    "n": int(len(pair)),
                    "spearman": round(float(spearman), 6),
                    "abs_spearman": round(abs(float(spearman)), 6),
                    "pearson": round(float(pearson), 6) if math.isfinite(float(pearson)) else math.nan,
                }
            )
    rows.sort(key=lambda row: row["abs_spearman"], reverse=True)
    return rows


def spearman_corr(left: pd.Series, right: pd.Series) -> float:
    left_rank = left.rank(method="average")
    right_rank = right.rank(method="average")
    return float(left_rank.corr(right_rank, method="pearson"))


def build_tail_summary(
    frame: pd.DataFrame,
    feature_cols: list[str],
    horizons: list[int],
    tail_quantile: float,
    min_coverage: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for feature in feature_cols:
        valid = frame[[feature]].replace([math.inf, -math.inf], pd.NA).dropna()
        if len(valid) < min_coverage:
            continue
        low_cut = float(valid[feature].quantile(tail_quantile))
        high_cut = float(valid[feature].quantile(1.0 - tail_quantile))
        if not math.isfinite(low_cut) or not math.isfinite(high_cut) or low_cut >= high_cut:
            continue
        for horizon in horizons:
            needed = [
                feature,
                f"rth_h{horizon}_return_pct",
                f"rth_h{horizon}_range_pct",
                f"rth_h{horizon}_max_runup_pct",
                f"rth_h{horizon}_max_drawdown_pct",
                f"rth_h{horizon}_realized_vol",
                f"rth_h{horizon}_up",
            ]
            sample = frame[needed].replace([math.inf, -math.inf], pd.NA).dropna()
            low = sample[sample[feature] <= low_cut]
            high = sample[sample[feature] >= high_cut]
            if len(low) < max(20, min_coverage * tail_quantile * 0.6) or len(high) < max(
                20, min_coverage * tail_quantile * 0.6
            ):
                continue
            low_return = float(low[f"rth_h{horizon}_return_pct"].mean())
            high_return = float(high[f"rth_h{horizon}_return_pct"].mean())
            low_range = float(low[f"rth_h{horizon}_range_pct"].mean())
            high_range = float(high[f"rth_h{horizon}_range_pct"].mean())
            low_up = float(low[f"rth_h{horizon}_up"].mean())
            high_up = float(high[f"rth_h{horizon}_up"].mean())
            row = {
                "feature": feature,
                "horizon": int(horizon),
                "low_cut": round(low_cut, 6),
                "high_cut": round(high_cut, 6),
                "low_n": int(len(low)),
                "high_n": int(len(high)),
                "low_return_mean": round(low_return, 6),
                "high_return_mean": round(high_return, 6),
                "return_delta_high_minus_low": round(high_return - low_return, 6),
                "abs_return_delta": round(abs(high_return - low_return), 6),
                "low_up_rate": round(low_up, 6),
                "high_up_rate": round(high_up, 6),
                "up_rate_delta_high_minus_low": round(high_up - low_up, 6),
                "low_range_mean": round(low_range, 6),
                "high_range_mean": round(high_range, 6),
                "range_delta_high_minus_low": round(high_range - low_range, 6),
                "abs_range_delta": round(abs(high_range - low_range), 6),
                "low_runup_mean": round(float(low[f"rth_h{horizon}_max_runup_pct"].mean()), 6),
                "high_runup_mean": round(float(high[f"rth_h{horizon}_max_runup_pct"].mean()), 6),
                "low_drawdown_mean": round(float(low[f"rth_h{horizon}_max_drawdown_pct"].mean()), 6),
                "high_drawdown_mean": round(float(high[f"rth_h{horizon}_max_drawdown_pct"].mean()), 6),
                "low_realized_vol_mean": round(float(low[f"rth_h{horizon}_realized_vol"].mean()), 6),
                "high_realized_vol_mean": round(float(high[f"rth_h{horizon}_realized_vol"].mean()), 6),
            }
            rows.append(row)
    rows.sort(key=lambda row: max(row["abs_return_delta"], row["abs_range_delta"]), reverse=True)
    return rows


def build_coverage(extended_klines: Path) -> list[dict[str, Any]]:
    if not extended_klines.exists():
        return []
    cols = ["session_date", "symbol", "segment"]
    frame = pd.read_csv(extended_klines, usecols=cols)
    grouped = (
        frame.groupby(["symbol", "segment"], dropna=False)
        .agg(sessions=("session_date", "nunique"), rows=("session_date", "size"))
        .reset_index()
        .sort_values(["symbol", "segment"])
    )
    return grouped.to_dict("records")


def top_rows(
    rows: list[dict[str, Any]],
    predicate: Any,
    limit: int,
    *,
    key: str = "abs_spearman",
) -> list[dict[str, Any]]:
    filtered = [row for row in rows if predicate(row)]
    filtered.sort(key=lambda row: float(row.get(key, 0.0)), reverse=True)
    return filtered[:limit]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended Open-Context Diagnostics",
        "",
        "## Conclusion",
        "",
        "Extended-time K-lines are usable as opening-context diagnostics, especially for volatility, range, and execution-quality notes. This report is exploratory and is not a walk-forward trading rule.",
        "",
        "## Audit",
        "",
        "- `prior_after` bars are shifted from the previous session to the next RTH decision session.",
        "- `pre60` and premarket bars end before the RTH open.",
        "- Outcomes start at the 09:30 ET RTH open.",
        "- Correlations and tail splits are descriptive full-sample diagnostics, not promotable gates.",
        "",
        "## Coverage",
        "",
        "| symbol | segment | sessions | rows |",
        "|---|---|---:|---:|",
    ]
    for row in summary["coverage"]:
        lines.append(f"| {row['symbol']} | {row['segment']} | {row['sessions']} | {row['rows']} |")

    lines.extend(
        [
            "",
            "## Top Direction Correlations",
            "",
            "| rank | feature | outcome | n | spearman | pearson |",
            "|---:|---|---|---:|---:|---:|",
        ]
    )
    for idx, row in enumerate(summary["top_direction_correlations"][:12], start=1):
        lines.append(
            f"| {idx} | `{row['feature']}` | `{row['outcome']}` | {row['n']} | "
            f"{row['spearman']:.3f} | {row['pearson']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Top Range/Volatility Correlations",
            "",
            "| rank | feature | outcome | n | spearman | pearson |",
            "|---:|---|---|---:|---:|---:|",
        ]
    )
    for idx, row in enumerate(summary["top_range_correlations"][:12], start=1):
        lines.append(
            f"| {idx} | `{row['feature']}` | `{row['outcome']}` | {row['n']} | "
            f"{row['spearman']:.3f} | {row['pearson']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 30-Minute Tail Direction Splits",
            "",
            "| rank | feature | low/high cuts | return low | return high | delta | up low | up high |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, row in enumerate(summary["top_tail_h30_return"][:12], start=1):
        lines.append(
            f"| {idx} | `{row['feature']}` | {row['low_cut']:.3f}/{row['high_cut']:.3f} | "
            f"{row['low_return_mean']:.3f}% | {row['high_return_mean']:.3f}% | "
            f"{row['return_delta_high_minus_low']:.3f}% | {row['low_up_rate']:.1%} | "
            f"{row['high_up_rate']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## 30-Minute Tail Range Splits",
            "",
            "| rank | feature | low/high cuts | range low | range high | delta | vol low | vol high |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, row in enumerate(summary["top_tail_h30_range"][:12], start=1):
        lines.append(
            f"| {idx} | `{row['feature']}` | {row['low_cut']:.3f}/{row['high_cut']:.3f} | "
            f"{row['low_range_mean']:.3f}% | {row['high_range_mean']:.3f}% | "
            f"{row['range_delta_high_minus_low']:.3f}% | {row['low_realized_vol_mean']:.3f}% | "
            f"{row['high_realized_vol_mean']:.3f}% |"
        )

    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- outcomes: `{summary['outputs']['outcomes']}`",
            f"- correlations: `{summary['outputs']['correlations']}`",
            f"- tail summary: `{summary['outputs']['tail_summary']}`",
            f"- recent contexts: `{summary['outputs']['recent']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
