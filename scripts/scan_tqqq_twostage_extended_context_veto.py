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

from diagnose_tqqq_twostage_fold4_extended_context import candidate_feature_columns  # noqa: E402
from mine_tqqq_scalps import to_native, write_rows  # noqa: E402


DEFAULT_FEATURES = (
    ROOT_DIR / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1/extended_path_features.csv"
)
DEFAULT_FOLD_ROWS = (
    ROOT_DIR
    / "data/research/tqqq_limit_order_ml_twostage_fold_stability_20260628_v1"
    / "limit_order_ml_fold_stability_rows.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_twostage_extended_context_veto_scan_20260628_v1"
DEFAULT_RUNS = [
    (
        "base_cap20_q094",
        ROOT_DIR / "data/research/tqqq_limit_order_manufacturing_ml_twostage_win_snaplong_t035s040h3_20260628_v1",
    ),
    (
        "daycap3_q094",
        ROOT_DIR / "data/research/tqqq_limit_order_manufacturing_ml_twostage_win_snaplong_t035s040h3_daycap3_20260628_v1",
    ),
    (
        "daycap5_q094",
        ROOT_DIR / "data/research/tqqq_limit_order_manufacturing_ml_twostage_win_snaplong_t035s040h3_daycap5_20260628_v1",
    ),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan causal extended-context vetoes for the two-stage limit-order ML candidate. "
            "Thresholds are computed from each fold's train window only."
        )
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--fold-rows", type=Path, default=DEFAULT_FOLD_ROWS)
    parser.add_argument("--run", action="append", default=None, help="label:/path/to/run_dir")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--validation-start", default="2025-10-27")
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument("--min-feature-trades", type=int, default=80)
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--min-validation-win-rate", type=float, default=0.60)
    parser.add_argument("--min-stress-validation-win-rate", type=float, default=0.60)
    parser.add_argument("--max-results", type=int, default=200)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(args.features)
    features["session_date"] = features["session_date"].astype(str)
    fold_rows = pd.read_csv(args.fold_rows)
    fold_rows["run_label"] = fold_rows["run_label"].astype(str)
    quantiles = [float(part.strip()) for part in args.quantiles.split(",") if part.strip()]
    runs = parse_runs(args.run) if args.run else DEFAULT_RUNS

    all_rows: list[dict[str, Any]] = []
    top_rows_by_run: dict[str, list[dict[str, Any]]] = {}
    baseline_rows: list[dict[str, Any]] = []

    for label, run_dir in runs:
        run_result = scan_run(
            label=label,
            run_dir=run_dir,
            features=features,
            fold_rows=fold_rows[fold_rows["run_label"] == label].copy(),
            quantiles=quantiles,
            validation_start=args.validation_start,
            recent_days=args.recent_days,
            min_feature_trades=args.min_feature_trades,
            min_validation_trades=args.min_validation_trades,
            min_validation_win_rate=args.min_validation_win_rate,
            min_stress_validation_win_rate=args.min_stress_validation_win_rate,
        )
        all_rows.extend(run_result["rows"])
        baseline_rows.append(run_result["baseline"])
        top_rows_by_run[label] = top_result_rows(run_result["rows"], args.max_results)

    result_rows = top_result_rows(all_rows, args.max_results)
    all_path = args.out_dir / "twostage_extended_context_veto_all_results.csv"
    top_path = args.out_dir / "twostage_extended_context_veto_top_results.csv"
    baseline_path = args.out_dir / "twostage_extended_context_veto_baselines.csv"
    report_path = args.out_dir / "twostage_extended_context_veto_report.md"
    summary_path = args.out_dir / "twostage_extended_context_veto_summary.json"

    write_rows(all_path, all_rows)
    write_rows(top_path, result_rows)
    write_rows(baseline_path, baseline_rows)
    summary = {
        "features": str(args.features),
        "fold_rows": str(args.fold_rows),
        "out_dir": str(args.out_dir),
        "validation_start": args.validation_start,
        "recent_days": args.recent_days,
        "quantiles": quantiles,
        "runs": [{"label": label, "run_dir": str(run_dir)} for label, run_dir in runs],
        "rows": len(all_rows),
        "baselines": baseline_rows,
        "top_results": result_rows[:50],
        "top_rows_by_run": {label: rows[:20] for label, rows in top_rows_by_run.items()},
        "outputs": {
            "all_results": str(all_path),
            "top_results": str(top_path),
            "baselines": str(baseline_path),
            "report": str(report_path),
            "summary_json": str(summary_path),
        },
        "audit": {
            "thresholds_from_train_fold_only": True,
            "uses_existing_selected_trade_artifacts": True,
            "does_not_retrain_or_reselect_ml_orders": True,
            "feature_selection_still_research_in_sample": True,
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def parse_runs(values: list[str]) -> list[tuple[str, Path]]:
    runs: list[tuple[str, Path]] = []
    for value in values:
        if ":" not in value:
            raise ValueError("--run must be label:path")
        label, raw_path = value.split(":", 1)
        runs.append((label, Path(raw_path)))
    return runs


def scan_run(
    *,
    label: str,
    run_dir: Path,
    features: pd.DataFrame,
    fold_rows: pd.DataFrame,
    quantiles: list[float],
    validation_start: str,
    recent_days: int,
    min_feature_trades: int,
    min_validation_trades: int,
    min_validation_win_rate: float,
    min_stress_validation_win_rate: float,
) -> dict[str, Any]:
    trades_path = run_dir / "limit_order_manufacturing_ml_top_trades.csv"
    summary_path = run_dir / "limit_order_manufacturing_ml_summary.json"
    if not trades_path.exists():
        raise FileNotFoundError(trades_path)
    trades = pd.read_csv(trades_path)
    trades["session_date"] = trades["session_date"].astype(str)
    trades["is_validation"] = trades["session_date"] >= validation_start
    adverse = 0.03
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        adverse = float(payload.get("audit", {}).get("label_exit_adverse_per_share", adverse))
    trades["stress_net_per_share"] = trades["net_per_share"].astype(float) - adverse
    trades["stress_net_pnl"] = trades["stress_net_per_share"] * trades["shares"].astype(float)
    trades["is_win"] = trades["net_pnl"].astype(float) > 0
    trades["is_stress_win"] = trades["stress_net_pnl"].astype(float) > 0

    last_day = date.fromisoformat(max(trades["session_date"]))
    recent_start = (last_day - timedelta(days=recent_days)).isoformat()
    trades["is_recent"] = trades["session_date"] >= recent_start

    merged = trades.merge(features, on="session_date", how="left", suffixes=("", "_feature")).copy()
    feature_cols = candidate_feature_columns(merged, min_feature_trades)
    baseline = {
        "run_label": label,
        "run_dir": str(run_dir),
        "adverse_exit_per_share": adverse,
        "recent_start": recent_start,
        **prefix_metrics("", metrics(merged)),
        **prefix_metrics("validation", metrics(merged[merged["is_validation"]])),
        **prefix_metrics("stress_validation", stress_metrics(merged[merged["is_validation"]])),
        **prefix_metrics("recent", metrics(merged[merged["is_recent"]])),
        **prefix_metrics("stress_all", stress_metrics(merged)),
        "feature_columns": len(feature_cols),
    }

    rows: list[dict[str, Any]] = []
    if fold_rows.empty:
        return {"baseline": baseline, "rows": rows}

    fold_rows = fold_rows.sort_values("fold").copy()
    for feature in feature_cols:
        feature_values_by_date = features.set_index("session_date")[feature]
        for quantile in quantiles:
            for keep_direction in ("keep_below_train_q", "keep_above_train_q"):
                kept_masks: list[pd.Series] = []
                threshold_rows: list[dict[str, Any]] = []
                for _, fold in fold_rows.iterrows():
                    train_start = str(fold["train_start"])
                    train_end = str(fold["train_end"])
                    test_start = str(fold["test_start"])
                    test_end = str(fold["test_end"])
                    train_values = pd.to_numeric(
                        features.loc[
                            (features["session_date"] >= train_start) & (features["session_date"] <= train_end),
                            feature,
                        ],
                        errors="coerce",
                    ).dropna()
                    if len(train_values) < 40:
                        threshold = math.nan
                    else:
                        threshold = float(train_values.quantile(quantile))
                    in_fold = (merged["session_date"] >= test_start) & (merged["session_date"] <= test_end)
                    values = pd.to_numeric(merged.loc[in_fold, feature], errors="coerce")
                    if math.isnan(threshold):
                        keep = pd.Series(False, index=values.index)
                    elif keep_direction == "keep_below_train_q":
                        keep = values < threshold
                    else:
                        keep = values > threshold
                    fold_mask = pd.Series(False, index=merged.index)
                    fold_mask.loc[keep.index] = keep.fillna(False)
                    kept_masks.append(fold_mask)
                    threshold_rows.append(
                        {
                            "fold": int(fold["fold"]),
                            "threshold": threshold,
                            "test_start": test_start,
                            "test_end": test_end,
                            "train_start": train_start,
                            "train_end": train_end,
                        }
                    )
                if not kept_masks:
                    continue
                keep_mask = kept_masks[0].copy()
                for mask in kept_masks[1:]:
                    keep_mask = keep_mask | mask
                kept = merged[keep_mask].copy()
                dropped = merged[~keep_mask].copy()
                validation = kept[kept["is_validation"]]
                row = {
                    "run_label": label,
                    "run_dir": str(run_dir),
                    "feature": feature,
                    "quantile": quantile,
                    "keep_direction": keep_direction,
                    "policy": policy_text(feature, quantile, keep_direction),
                    "fold_threshold_min": safe_numeric_min([item["threshold"] for item in threshold_rows]),
                    "fold_threshold_median": safe_numeric_median([item["threshold"] for item in threshold_rows]),
                    "fold_threshold_max": safe_numeric_max([item["threshold"] for item in threshold_rows]),
                    "baseline_trades": int(len(merged)),
                    "baseline_net": safe_sum(merged["net_pnl"]),
                    "baseline_validation_trades": int(merged["is_validation"].sum()),
                    "baseline_validation_net": safe_sum(merged.loc[merged["is_validation"], "net_pnl"]),
                    "kept_trades": int(len(kept)),
                    "dropped_trades": int(len(dropped)),
                    "dropped_net": safe_sum(dropped["net_pnl"]),
                    "dropped_stress_net": safe_sum(dropped["stress_net_pnl"]),
                    **prefix_metrics("", metrics(kept)),
                    **prefix_metrics("validation", metrics(validation)),
                    **prefix_metrics("stress_validation", stress_metrics(validation)),
                    **prefix_metrics("recent", metrics(kept[kept["is_recent"]])),
                    **prefix_metrics("stress_all", stress_metrics(kept)),
                }
                row["validation_gate_pass"] = bool(
                    row["validation_trades"] >= min_validation_trades
                    and row["validation_win_rate"] >= min_validation_win_rate
                    and row["validation_net"] > 0
                )
                row["stress_validation_gate_pass"] = bool(
                    row["stress_validation_trades"] >= min_validation_trades
                    and row["stress_validation_win_rate"] >= min_stress_validation_win_rate
                    and row["stress_validation_net"] > 0
                )
                row["all_positive"] = bool(row["net"] > 0 and row["stress_all_net"] > 0)
                row["recent_positive"] = bool(row["recent_net"] > 0)
                row["hard_pass"] = bool(
                    row["validation_gate_pass"]
                    and row["stress_validation_gate_pass"]
                    and row["all_positive"]
                    and row["recent_positive"]
                )
                row["score"] = score_row(row)
                rows.append(row)
    return {"baseline": baseline, "rows": rows}


def policy_text(feature: str, quantile: float, keep_direction: str) -> str:
    op = "<" if keep_direction == "keep_below_train_q" else ">"
    return f"keep if {feature} {op} train q{quantile:.2f}"


def metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "trades": 0,
            "sessions": 0,
            "win_rate": 0.0,
            "net": 0.0,
            "avg_net": 0.0,
            "target_exits": 0,
            "stop_exits": 0,
            "time_exits": 0,
        }
    net = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    return {
        "trades": int(len(frame)),
        "sessions": int(frame["session_date"].nunique()),
        "win_rate": safe_mean(net > 0),
        "net": float(net.sum()),
        "avg_net": float(net.mean()),
        "target_exits": int((frame["outcome"].astype(str) == "target").sum()) if "outcome" in frame else 0,
        "stop_exits": int((frame["outcome"].astype(str) == "stop").sum()) if "outcome" in frame else 0,
        "time_exits": int((frame["outcome"].astype(str) == "time_exit").sum()) if "outcome" in frame else 0,
    }


def stress_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"trades": 0, "win_rate": 0.0, "net": 0.0, "avg_net": 0.0}
    net = pd.to_numeric(frame["stress_net_pnl"], errors="coerce").fillna(0.0)
    return {
        "trades": int(len(frame)),
        "win_rate": safe_mean(net > 0),
        "net": float(net.sum()),
        "avg_net": float(net.mean()),
    }


def prefix_metrics(prefix: str, values: dict[str, Any]) -> dict[str, Any]:
    if not prefix:
        return values
    return {f"{prefix}_{key}": value for key, value in values.items()}


def score_row(row: dict[str, Any]) -> float:
    score = 0.0
    score += float(row.get("stress_all_net", 0.0)) * 2.0
    score += float(row.get("stress_validation_net", 0.0)) * 1.0
    score += float(row.get("recent_net", 0.0)) * 0.5
    score += float(row.get("validation_net", 0.0)) * 0.5
    score += 500.0 if row.get("hard_pass") else 0.0
    score += 250.0 if row.get("stress_validation_gate_pass") else 0.0
    score -= max(0, 50 - int(row.get("validation_trades", 0))) * 25.0
    return score


def top_result_rows(rows: list[dict[str, Any]], max_results: int) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (bool(row.get("hard_pass")), float(row.get("score", 0.0))), reverse=True)[
        :max_results
    ]


def safe_sum(values: Any) -> float:
    return float(pd.to_numeric(values, errors="coerce").fillna(0.0).sum())


def safe_mean(values: Any) -> float:
    numeric = pd.to_numeric(values, errors="coerce")
    clean = numeric.dropna()
    if clean.empty:
        return 0.0
    return float(clean.mean())


def safe_numeric_min(values: list[float]) -> float:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    return min(clean) if clean else math.nan


def safe_numeric_median(values: list[float]) -> float:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return math.nan
    return float(pd.Series(clean).median())


def safe_numeric_max(values: list[float]) -> float:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    return max(clean) if clean else math.nan


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Two-Stage Extended-Context Veto Scan",
        "",
        "## Conclusion",
        "",
        (
            "This scan applies extended-time context gates causally: each fold's threshold is computed "
            "from that fold's training window only. Feature family selection is still research-stage."
        ),
        "",
        "## Baselines",
        "",
        "| run | validation | stress validation | all | stress all | recent |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["baselines"]:
        lines.append(
            f"| `{row['run_label']}` | {row['validation_trades']} / {row['validation_win_rate']:.1%} / "
            f"`${row['validation_net']:,.2f}` | {row['stress_validation_win_rate']:.1%} / "
            f"`${row['stress_validation_net']:,.2f}` | `${row['net']:,.2f}` | "
            f"`${row['stress_all_net']:,.2f}` | `${row['recent_net']:,.2f}` |"
        )
    lines.extend(
        [
            "",
            "## Top Results",
            "",
            "| run | policy | validation | stress validation | all | stress all | recent | hard |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["top_results"][:30]:
        lines.append(
            f"| `{row['run_label']}` | `{row['policy']}` | {row['validation_trades']} / "
            f"{row['validation_win_rate']:.1%} / `${row['validation_net']:,.2f}` | "
            f"{row['stress_validation_win_rate']:.1%} / `${row['stress_validation_net']:,.2f}` | "
            f"`${row['net']:,.2f}` | `${row['stress_all_net']:,.2f}` | "
            f"`${row['recent_net']:,.2f}` | {row['hard_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- All results: `{summary['outputs']['all_results']}`",
            f"- Top results: `{summary['outputs']['top_results']}`",
            f"- Baselines: `{summary['outputs']['baselines']}`",
            "",
            "## Read",
            "",
            (
                "A high-ranked veto is a candidate for a full scanner retest, not a deployment rule. "
                "The next valid step is to bake the chosen feature family into the original order-selection "
                "walk-forward process and rerun threshold selection inside train folds."
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
