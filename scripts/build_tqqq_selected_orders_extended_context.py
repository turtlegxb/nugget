from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1/extended_path_features.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_selected_orders_extended_context_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Attach reconstructed walk-forward fold windows and extended-session features to selected orders."
    )
    parser.add_argument("--orders", type=Path, required=True)
    parser.add_argument("--fold-audit", type=Path, required=True)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--output-name", default="selected_orders_with_extended_context.csv")
    parser.add_argument("--quantile", type=float, default=None)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orders = pd.read_csv(args.orders)
    folds = pd.read_csv(args.fold_audit)
    features = pd.read_csv(args.extended_features)

    orders["session_date"] = orders["session_date"].astype(str)
    features["session_date"] = features["session_date"].astype(str)
    folds = filter_folds(folds, args.quantile)
    fold_frame = assign_folds(orders, folds)
    enriched = orders.merge(fold_frame, on="session_date", how="left")
    before = len(enriched)
    enriched = enriched.dropna(subset=["wf_train_start", "wf_train_end", "wf_test_start", "wf_test_end"]).copy()
    dropped_missing_fold = before - len(enriched)

    feature_cols = [column for column in features.columns if column != "session_date"]
    enriched = enriched.merge(features, on="session_date", how="left", suffixes=("", "_ext"))
    if "wf_position_scale" not in enriched.columns:
        enriched["wf_position_scale"] = pd.to_numeric(enriched.get("position_scale", 1.0), errors="coerce").fillna(1.0)

    chronological = bool((enriched["wf_train_end"].astype(str) < enriched["session_date"].astype(str)).all())
    output_path = args.out_dir / args.output_name
    report_path = args.out_dir / f"{Path(args.output_name).stem}_report.md"
    summary_path = args.out_dir / f"{Path(args.output_name).stem}_summary.json"
    enriched.to_csv(output_path, index=False)

    coverage_features = [
        "qqq_path_prior_after_max_drawdown_pct",
        "qqq_path_prior_after_max_runup_pct",
        "qqq_path_pre60_realized_vol",
        "tqqq_path_pre60_realized_vol",
        "x_path_pre60_risk_on_pct",
        "x_path_tqqq_pre60_beta_residual_pct",
    ]
    coverage = []
    for feature in coverage_features:
        if feature in enriched.columns:
            values = pd.to_numeric(enriched[feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
            coverage.append({"feature": feature, "nonnull_orders": int(values.notna().sum()), "unique_values": int(values.nunique(dropna=True))})

    summary = {
        "orders": str(args.orders),
        "fold_audit": str(args.fold_audit),
        "extended_features": str(args.extended_features),
        "output_orders": str(output_path),
        "source_orders": int(len(orders)),
        "enriched_orders": int(len(enriched)),
        "dropped_missing_fold": int(dropped_missing_fold),
        "extended_feature_columns": int(len(feature_cols)),
        "chronological_fold_check": chronological,
        "max_orders_per_session": int(enriched.groupby("session_date").size().max()) if len(enriched) else 0,
        "feature_coverage": coverage,
        "outputs": {"orders": str(output_path), "report": str(report_path), "summary_json": str(summary_path)},
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def filter_folds(folds: pd.DataFrame, quantile: float | None) -> pd.DataFrame:
    out = folds.copy()
    if quantile is not None and "quantile" in out.columns:
        out = out[pd.to_numeric(out["quantile"], errors="coerce").sub(float(quantile)).abs() < 1e-9].copy()
    required = {"fold", "train_start", "train_end", "test_start", "test_end"}
    missing = sorted(required - set(out.columns))
    if missing:
        raise RuntimeError(f"Fold audit missing columns: {missing}")
    if out.empty:
        raise RuntimeError("No fold rows remain after quantile filtering.")
    return out.sort_values(["test_start", "test_end", "fold"]).reset_index(drop=True)


def assign_folds(orders: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    assigned: set[str] = set()
    for fold in folds.to_dict("records"):
        mask = orders["session_date"].between(str(fold["test_start"]), str(fold["test_end"]))
        for session_date in sorted(orders.loc[mask, "session_date"].astype(str).unique()):
            if session_date in assigned:
                continue
            assigned.add(session_date)
            rows.append(
                {
                    "session_date": session_date,
                    "wf_fold": int(fold["fold"]),
                    "wf_train_start": str(fold["train_start"]),
                    "wf_train_end": str(fold["train_end"]),
                    "wf_test_start": str(fold["test_start"]),
                    "wf_test_end": str(fold["test_end"]),
                }
            )
    return pd.DataFrame(rows)


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Selected Orders Extended Context",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- fold audit: `{summary['fold_audit']}`",
        f"- extended features: `{summary['extended_features']}`",
        f"- output orders: `{summary['output_orders']}`",
        f"- source orders: {summary['source_orders']}",
        f"- enriched orders: {summary['enriched_orders']}",
        f"- missing fold rows dropped: {summary['dropped_missing_fold']}",
        f"- extended/path columns available: {summary['extended_feature_columns']}",
        f"- chronological fold check: `{summary['chronological_fold_check']}`",
        f"- max orders per session: {summary['max_orders_per_session']}",
        "",
        "## Feature Coverage",
        "",
        "| feature | nonnull orders | unique values |",
        "|---|---:|---:|",
    ]
    for row in summary["feature_coverage"]:
        lines.append(f"| `{row['feature']}` | {row['nonnull_orders']} | {row['unique_values']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            pass
    return value


if __name__ == "__main__":
    raise SystemExit(main())
