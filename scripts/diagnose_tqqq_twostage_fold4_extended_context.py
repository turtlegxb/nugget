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

from mine_tqqq_scalps import to_native, write_rows  # noqa: E402


DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_limit_order_manufacturing_ml_twostage_win_snaplong_t035s040h3_20260628_v1"
    / "twostage_win_snaplong_q094_enriched_trades.csv"
)
DEFAULT_FEATURES = (
    ROOT_DIR / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1/extended_path_features.csv"
)
DEFAULT_FOLD_ROWS = (
    ROOT_DIR
    / "data/research/tqqq_limit_order_ml_twostage_fold_stability_20260628_v1"
    / "limit_order_ml_fold_stability_rows.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_twostage_fold4_extended_context_diagnostics_20260628_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose whether causal extended-time path features distinguish the worst "
            "two-stage limit-order ML fold from the rest of the selected filled trades."
        )
    )
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--fold-rows", type=Path, default=DEFAULT_FOLD_ROWS)
    parser.add_argument("--run-label", default="base_cap20_q094")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--validation-start", default="2025-10-27")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-feature-trades", type=int, default=80)
    parser.add_argument("--min-feature-sessions", type=int, default=40)
    parser.add_argument("--min-kept-validation-trades", type=int, default=50)
    parser.add_argument("--tail-quantiles", default="0.20,0.35,0.50,0.65,0.80")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    trades = pd.read_csv(args.trades)
    features = pd.read_csv(args.features)
    fold_rows = pd.read_csv(args.fold_rows)

    trades["session_date"] = trades["session_date"].astype(str)
    features["session_date"] = features["session_date"].astype(str)
    fold_rows["test_start"] = fold_rows["test_start"].astype(str)
    fold_rows["test_end"] = fold_rows["test_end"].astype(str)

    fold_row = select_fold_row(fold_rows, args.run_label, args.fold)
    fold = int(fold_row["fold"])
    fold_start = str(fold_row["test_start"])
    fold_end = str(fold_row["test_end"])

    enriched = trades.merge(features, on="session_date", how="left", suffixes=("", "_feature"))
    enriched["is_bad_fold"] = (
        (enriched["session_date"] >= fold_start) & (enriched["session_date"] <= fold_end)
    )
    enriched["is_validation"] = enriched["session_date"] >= args.validation_start
    enriched["is_win"] = enriched["net_pnl"].astype(float) > 0

    feature_cols = candidate_feature_columns(enriched, args.min_feature_trades)
    feature_rows = feature_separation_rows(enriched, feature_cols, args.min_feature_trades)

    session_frame = session_level_frame(enriched, feature_cols)
    session_feature_cols = [
        col
        for col in feature_cols
        if col in session_frame.columns and session_frame[col].notna().sum() >= args.min_feature_sessions
    ]
    session_rows = session_separation_rows(session_frame, session_feature_cols, args.min_feature_sessions)

    quantiles = [float(part.strip()) for part in args.tail_quantiles.split(",") if part.strip()]
    gate_rows = gate_diagnostic_rows(
        enriched,
        feature_cols,
        quantiles,
        min_kept_validation_trades=args.min_kept_validation_trades,
    )

    feature_path = args.out_dir / "fold4_extended_feature_trade_separation.csv"
    session_path = args.out_dir / "fold4_extended_feature_session_separation.csv"
    gate_path = args.out_dir / "fold4_extended_context_gate_diagnostics.csv"
    enriched_path = args.out_dir / "fold4_trades_with_extended_context.csv"
    summary_path = args.out_dir / "fold4_extended_context_diagnostics_summary.json"
    report_path = args.out_dir / "fold4_extended_context_diagnostics_report.md"

    write_rows(feature_path, feature_rows)
    write_rows(session_path, session_rows)
    write_rows(gate_path, gate_rows)
    write_rows(enriched_path, enriched[base_output_columns(enriched, feature_cols)].to_dict("records"))

    summary = {
        "trades": str(args.trades),
        "features": str(args.features),
        "fold_rows": str(args.fold_rows),
        "run_label": args.run_label,
        "fold": fold,
        "fold_start": fold_start,
        "fold_end": fold_end,
        "validation_start": args.validation_start,
        "out_dir": str(args.out_dir),
        "trades_total": int(len(enriched)),
        "bad_fold_trades": int(enriched["is_bad_fold"].sum()),
        "bad_fold_sessions": int(enriched.loc[enriched["is_bad_fold"], "session_date"].nunique()),
        "bad_fold_net": safe_sum(enriched.loc[enriched["is_bad_fold"], "net_pnl"]),
        "bad_fold_win_rate": safe_mean(enriched.loc[enriched["is_bad_fold"], "is_win"]),
        "other_trades": int((~enriched["is_bad_fold"]).sum()),
        "other_net": safe_sum(enriched.loc[~enriched["is_bad_fold"], "net_pnl"]),
        "other_win_rate": safe_mean(enriched.loc[~enriched["is_bad_fold"], "is_win"]),
        "feature_columns": int(len(feature_cols)),
        "session_feature_columns": int(len(session_feature_cols)),
        "top_trade_separators": top_rows(feature_rows, 20, "abs_effect_size"),
        "top_session_separators": top_rows(session_rows, 20, "abs_effect_size"),
        "top_gate_diagnostics": top_gate_rows(gate_rows, 20),
        "outputs": {
            "trade_separation": str(feature_path),
            "session_separation": str(session_path),
            "gate_diagnostics": str(gate_path),
            "enriched_trades": str(enriched_path),
            "summary_json": str(summary_path),
            "report": str(report_path),
        },
        "audit": {
            "diagnostic_only": True,
            "uses_known_before_or_at_open_features": True,
            "no_trade_reselection_or_retraining": True,
            "requires_walkforward_retest_before_policy_use": True,
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def select_fold_row(frame: pd.DataFrame, run_label: str, fold: int | None) -> pd.Series:
    subset = frame[frame["run_label"].astype(str) == run_label].copy()
    if subset.empty:
        raise ValueError(f"No fold rows for run_label={run_label}")
    subset["fold_total_net_pnl"] = pd.to_numeric(subset["fold_total_net_pnl"], errors="coerce")
    if fold is None:
        active = subset[subset["fold_trades"].astype(int) > 0].copy()
        if active.empty:
            raise ValueError(f"No active folds for run_label={run_label}")
        return active.sort_values("fold_total_net_pnl", ascending=True).iloc[0]
    picked = subset[subset["fold"].astype(int) == int(fold)]
    if picked.empty:
        raise ValueError(f"No fold={fold} for run_label={run_label}")
    return picked.iloc[0]


def candidate_feature_columns(frame: pd.DataFrame, min_feature_trades: int) -> list[str]:
    allowed_tokens = (
        "_path_pre_",
        "_path_pre60_",
        "_path_pre30_",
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
        "x_pre60_",
        "x_open_930_",
        "x_qqq_spy_",
    )
    blocked_tokens = (
        "_path_pre_open",
        "_path_pre_high",
        "_path_pre_low",
        "_path_pre_close",
        "_path_pre60_open",
        "_path_pre60_high",
        "_path_pre60_low",
        "_path_pre60_close",
        "_path_prior_after_open",
        "_path_prior_after_high",
        "_path_prior_after_low",
        "_path_prior_after_close",
    )
    cols: list[str] = []
    for col in frame.columns:
        if col in {"session_date", "signal_time", "entry_time", "exit_time"}:
            continue
        if not any(token in col for token in allowed_tokens):
            continue
        if any(token in col for token in blocked_tokens):
            continue
        numeric = pd.to_numeric(frame[col], errors="coerce")
        if numeric.notna().sum() < min_feature_trades:
            continue
        if numeric.nunique(dropna=True) < 3:
            continue
        cols.append(col)
    return cols


def feature_separation_rows(frame: pd.DataFrame, feature_cols: list[str], min_count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    bad = frame["is_bad_fold"].astype(bool)
    for col in feature_cols:
        values = pd.to_numeric(frame[col], errors="coerce")
        if values.notna().sum() < min_count:
            continue
        bad_values = values[bad & values.notna()]
        other_values = values[(~bad) & values.notna()]
        if len(bad_values) < 5 or len(other_values) < 20:
            continue
        row = separation_row(col, bad_values, other_values)
        row["bad_trades"] = int(len(bad_values))
        row["other_trades"] = int(len(other_values))
        rows.append(row)
    return sorted(rows, key=lambda row: row["abs_effect_size"], reverse=True)


def session_level_frame(frame: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    agg: dict[str, Any] = {
        "is_bad_fold": "max",
        "is_validation": "max",
        "net_pnl": "sum",
        "is_win": "mean",
        "strategy_key": "count",
    }
    for col in feature_cols:
        agg[col] = "first"
    session = frame.groupby("session_date", as_index=False).agg(agg)
    session = session.rename(columns={"strategy_key": "trades", "is_win": "win_rate"})
    return session


def session_separation_rows(frame: pd.DataFrame, feature_cols: list[str], min_count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    bad = frame["is_bad_fold"].astype(bool)
    for col in feature_cols:
        values = pd.to_numeric(frame[col], errors="coerce")
        if values.notna().sum() < min_count:
            continue
        bad_values = values[bad & values.notna()]
        other_values = values[(~bad) & values.notna()]
        if len(bad_values) < 3 or len(other_values) < 20:
            continue
        row = separation_row(col, bad_values, other_values)
        row["bad_sessions"] = int(len(bad_values))
        row["other_sessions"] = int(len(other_values))
        rows.append(row)
    return sorted(rows, key=lambda row: row["abs_effect_size"], reverse=True)


def separation_row(feature: str, bad_values: pd.Series, other_values: pd.Series) -> dict[str, Any]:
    all_values = pd.concat([bad_values, other_values], ignore_index=True)
    pooled_std = float(all_values.std(ddof=0))
    bad_mean = float(bad_values.mean())
    other_mean = float(other_values.mean())
    effect = (bad_mean - other_mean) / pooled_std if pooled_std > 1e-12 else 0.0
    return {
        "feature": feature,
        "bad_mean": bad_mean,
        "other_mean": other_mean,
        "delta_mean": bad_mean - other_mean,
        "bad_median": float(bad_values.median()),
        "other_median": float(other_values.median()),
        "delta_median": float(bad_values.median() - other_values.median()),
        "bad_q25": float(bad_values.quantile(0.25)),
        "bad_q75": float(bad_values.quantile(0.75)),
        "other_q25": float(other_values.quantile(0.25)),
        "other_q75": float(other_values.quantile(0.75)),
        "effect_size": effect,
        "abs_effect_size": abs(effect),
        "bad_mean_percentile": percentile_rank(all_values, bad_mean),
        "bad_median_percentile": percentile_rank(all_values, float(bad_values.median())),
    }


def gate_diagnostic_rows(
    frame: pd.DataFrame,
    feature_cols: list[str],
    quantiles: list[float],
    *,
    min_kept_validation_trades: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    all_net = safe_sum(frame["net_pnl"])
    bad_net = safe_sum(frame.loc[frame["is_bad_fold"], "net_pnl"])
    for col in feature_cols:
        values = pd.to_numeric(frame[col], errors="coerce")
        clean = values.dropna()
        if len(clean) < 80 or clean.nunique() < 3:
            continue
        for q in quantiles:
            threshold = float(clean.quantile(q))
            for direction in ("drop_low", "drop_high"):
                if direction == "drop_low":
                    keep = values > threshold
                    dropped_condition = f"{col} <= q{q:.2f} ({threshold:.6g})"
                else:
                    keep = values < threshold
                    dropped_condition = f"{col} >= q{q:.2f} ({threshold:.6g})"
                keep = keep.fillna(False)
                kept = frame[keep].copy()
                dropped = frame[~keep].copy()
                kept_validation = kept[kept["is_validation"]]
                dropped_bad = dropped[dropped["is_bad_fold"]]
                kept_bad = kept[kept["is_bad_fold"]]
                if len(kept_validation) < min_kept_validation_trades:
                    continue
                dropped_bad_net = safe_sum(dropped_bad["net_pnl"])
                kept_bad_net = safe_sum(kept_bad["net_pnl"])
                row = {
                    "feature": col,
                    "direction": direction,
                    "quantile": q,
                    "threshold": threshold,
                    "veto_condition": dropped_condition,
                    "all_trades": int(len(frame)),
                    "all_net": all_net,
                    "kept_trades": int(len(kept)),
                    "kept_sessions": int(kept["session_date"].nunique()),
                    "kept_win_rate": safe_mean(kept["is_win"]),
                    "kept_net": safe_sum(kept["net_pnl"]),
                    "dropped_trades": int(len(dropped)),
                    "dropped_net": safe_sum(dropped["net_pnl"]),
                    "net_delta_vs_all": safe_sum(kept["net_pnl"]) - all_net,
                    "validation_kept_trades": int(len(kept_validation)),
                    "validation_kept_win_rate": safe_mean(kept_validation["is_win"]),
                    "validation_kept_net": safe_sum(kept_validation["net_pnl"]),
                    "bad_fold_total_trades": int(frame["is_bad_fold"].sum()),
                    "bad_fold_total_net": bad_net,
                    "bad_fold_dropped_trades": int(len(dropped_bad)),
                    "bad_fold_dropped_net": dropped_bad_net,
                    "bad_fold_kept_trades": int(len(kept_bad)),
                    "bad_fold_kept_net": kept_bad_net,
                    "bad_fold_loss_removed": -dropped_bad_net if dropped_bad_net < 0 else 0.0,
                    "bad_fold_trade_drop_rate": safe_div(len(dropped_bad), int(frame["is_bad_fold"].sum())),
                }
                rows.append(row)
    return sorted(rows, key=gate_score, reverse=True)


def gate_score(row: dict[str, Any]) -> float:
    removed = float(row.get("bad_fold_loss_removed", 0.0))
    drop_rate = float(row.get("bad_fold_trade_drop_rate", 0.0))
    validation_net = float(row.get("validation_kept_net", 0.0))
    net_delta = float(row.get("net_delta_vs_all", 0.0))
    return removed * (0.5 + drop_rate) + max(validation_net, 0.0) * 0.05 + net_delta * 0.1


def base_output_columns(frame: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    base = [
        "session_date",
        "is_bad_fold",
        "is_validation",
        "signal_time",
        "entry_time",
        "exit_time",
        "limit_price",
        "entry",
        "exit",
        "net_pnl",
        "outcome",
        "ml_score",
        "ml_fill_probability",
        "ml_edge_score",
    ]
    useful = [
        "tqqq_path_pre60_realized_vol",
        "tqqq_path_pre60_return_pct",
        "tqqq_path_pre60_range_pct",
        "tqqq_path_pre60_close_pos",
        "qqq_path_pre60_realized_vol",
        "qqq_path_pre60_return_pct",
        "qqq_path_pre60_range_pct",
        "qqq_path_pre60_close_pos",
        "x_path_qqq_spy_pre60_spread_pct",
        "x_path_pre60_risk_on_pct",
        "tqqq_open_930_gap_pct",
        "qqq_open_930_gap_pct",
        "tqqq_open_930_pre_range_pos",
        "qqq_open_930_pre_range_pos",
        "tqqq_path_prior_after_max_runup_pct",
        "qqq_path_prior_after_max_runup_pct",
    ]
    cols = [col for col in base if col in frame.columns]
    cols.extend([col for col in useful if col in frame.columns and col not in cols])
    for col in feature_cols[:40]:
        if col not in cols:
            cols.append(col)
    return cols


def top_rows(rows: list[dict[str, Any]], n: int, key: str) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: abs(float(row.get(key, 0.0))), reverse=True)[:n]


def top_gate_rows(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    eligible = [
        row
        for row in rows
        if int(row.get("bad_fold_dropped_trades", 0)) > 0 and float(row.get("validation_kept_net", 0.0)) > 0
    ]
    return sorted(eligible, key=gate_score, reverse=True)[:n]


def percentile_rank(values: pd.Series, value: float) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return math.nan
    return float((clean <= value).mean())


def safe_sum(values: Any) -> float:
    numeric = pd.to_numeric(values, errors="coerce")
    return float(numeric.dropna().sum())


def safe_mean(values: Any) -> float:
    numeric = pd.to_numeric(values, errors="coerce")
    clean = numeric.dropna()
    if clean.empty:
        return math.nan
    return float(clean.mean())


def safe_div(numerator: float, denominator: float) -> float:
    if abs(float(denominator)) < 1e-12:
        return math.nan
    return float(numerator) / float(denominator)


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Two-Stage Fold-4 Extended-Context Diagnostics",
        "",
        "## Conclusion",
        "",
        (
            "This is a diagnostic pass, not a promotable rule. It checks whether known-before-or-at-open "
            "extended-time features distinguish the worst fold from the rest of the filled trades."
        ),
        "",
        "## Fold",
        "",
        f"- Run: `{summary['run_label']}`",
        f"- Fold: `{summary['fold']}`",
        f"- Window: `{summary['fold_start']}` to `{summary['fold_end']}`",
        f"- Bad-fold trades: {summary['bad_fold_trades']}",
        f"- Bad-fold sessions: {summary['bad_fold_sessions']}",
        f"- Bad-fold win: {summary['bad_fold_win_rate']:.1%}",
        f"- Bad-fold net: `${summary['bad_fold_net']:,.2f}`",
        f"- Other trades: {summary['other_trades']}",
        f"- Other win: {summary['other_win_rate']:.1%}",
        f"- Other net: `${summary['other_net']:,.2f}`",
        "",
        "## Top Trade-Level Separators",
        "",
        "| feature | bad mean | other mean | effect | bad percentile |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary["top_trade_separators"][:15]:
        lines.append(
            f"| `{row['feature']}` | {row['bad_mean']:.6g} | {row['other_mean']:.6g} | "
            f"{row['effect_size']:.2f} | {row['bad_mean_percentile']:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Top Session-Level Separators",
            "",
            "| feature | bad mean | other mean | effect | bad percentile |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in summary["top_session_separators"][:15]:
        lines.append(
            f"| `{row['feature']}` | {row['bad_mean']:.6g} | {row['other_mean']:.6g} | "
            f"{row['effect_size']:.2f} | {row['bad_mean_percentile']:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Top In-Sample Veto Diagnostics",
            "",
            "| veto | kept trades | validation kept | validation net | bad dropped | bad kept net | kept net |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["top_gate_diagnostics"][:15]:
        lines.append(
            f"| `{row['veto_condition']}` | {row['kept_trades']} | {row['validation_kept_trades']} | "
            f"`${row['validation_kept_net']:,.2f}` | {row['bad_fold_dropped_trades']} | "
            f"`${row['bad_fold_kept_net']:,.2f}` | `${row['kept_net']:,.2f}` |"
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- Trade separation: `{summary['outputs']['trade_separation']}`",
            f"- Session separation: `{summary['outputs']['session_separation']}`",
            f"- Gate diagnostics: `{summary['outputs']['gate_diagnostics']}`",
            f"- Enriched trades: `{summary['outputs']['enriched_trades']}`",
            "",
            "## Read",
            "",
            (
                "Any veto above is in-sample. A usable policy must be rebuilt inside the same chronological "
                "walk-forward scanner with train-fold quantile thresholds before it can affect paper trading."
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
