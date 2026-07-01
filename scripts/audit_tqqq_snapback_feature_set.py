from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_limit_order_manufacturing_ml import (  # noqa: E402
    DEFAULT_DATA,
    add_known_categorical_features,
    add_path_labels,
    feature_matrix,
    model_feature_columns,
    parse_brackets,
)
from scan_tqqq_snapback_multiobjective_selector import (  # noqa: E402
    add_robust_label_columns,
    adverse_key,
    fit_classifier,
    robust_adverses,
)


DEFAULT_ORDER_UNIVERSE = (
    ROOT_DIR
    / "data/research/tqqq_snapback_h8_goalaware_frequency_expectancy_scan_20260629_v1"
    / "multiobjective_order_universe.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snapback_h10_feature_audit_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the current TQQQ snapback ML feature set with walk-forward missingness, "
            "stability, correlation and permutation importance diagnostics."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--order-universe", type=Path, default=DEFAULT_ORDER_UNIVERSE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--brackets", default="0.70:0.40:10")
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--label-exit-adverse-per-share", type=float, default=0.01)
    parser.add_argument("--robust-adverses-per-share", default="0.01,0.05")
    parser.add_argument("--robust-score-weights", default="")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--min-edge-train-rows", type=int, default=300)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-leaf-nodes", type=int, default=12)
    parser.add_argument("--min-samples-leaf", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=0.045)
    parser.add_argument("--l2", type=float, default=0.10)
    parser.add_argument("--importance-sample-rows", type=int, default=4000)
    parser.add_argument("--permutation-repeats", type=int, default=2)
    parser.add_argument("--correlation-sample-rows", type=int, default=60000)
    parser.add_argument("--random-seed", type=int, default=20260629)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    split_date = validation_split_date(sessions)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.order_universe)
    orders["session_date"] = orders["session_date"].astype(str)
    orders = add_known_categorical_features(orders)
    orders = orders[orders["session_date"].isin(date_ord)].copy()
    orders["date_ord"] = orders["session_date"].map(date_ord).astype(int)
    feature_columns = model_feature_columns(orders)
    if not feature_columns:
        raise RuntimeError("No numeric feature columns found.")

    exit_specs = parse_brackets(args.brackets)
    if len(exit_specs) != 1:
        raise ValueError("--brackets must contain exactly one target:stop:hold spec for this audit.")
    labeled = add_path_labels(orders, sessions, exit_specs[0], args)
    add_robust_label_columns(labeled, args)
    x_all = feature_matrix(labeled, feature_columns)
    date_values = labeled["date_ord"].to_numpy(dtype=int)

    feature_rows = build_feature_rows(labeled, x_all, feature_columns, args)
    fold_importance_rows, fold_summary_rows = walk_forward_importance(
        labeled=labeled,
        x_all=x_all,
        dates=dates,
        date_values=date_values,
        feature_columns=feature_columns,
        args=args,
    )
    stability_rows = walk_forward_stability(
        labeled=labeled,
        feature_columns=feature_columns,
        dates=dates,
        date_values=date_values,
        args=args,
    )
    correlation_rows, max_corr = correlation_audit(x_all, feature_columns, args)
    final_rows = merge_feature_audit(
        feature_rows=feature_rows,
        stability_rows=stability_rows,
        importance_rows=fold_importance_rows,
        max_corr=max_corr,
    )

    rows_path = args.out_dir / "feature_audit_rows.csv"
    folds_path = args.out_dir / "feature_fold_importance.csv"
    fold_summary_path = args.out_dir / "feature_fold_summary.csv"
    stability_path = args.out_dir / "feature_stability_rows.csv"
    corr_path = args.out_dir / "feature_correlation_pairs.csv"
    report_path = args.out_dir / "feature_audit_report.md"
    summary_path = args.out_dir / "feature_audit_summary.json"

    write_rows(rows_path, final_rows)
    write_rows(folds_path, fold_importance_rows)
    write_rows(fold_summary_path, fold_summary_rows)
    write_rows(stability_path, stability_rows)
    write_rows(corr_path, correlation_rows)

    summary = {
        "data": str(args.data),
        "order_universe": str(args.order_universe),
        "out_dir": str(args.out_dir),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "order_rows": int(len(orders)),
        "feature_count": len(feature_columns),
        "exit": {
            "target_per_share": exit_specs[0].target_per_share,
            "stop_per_share": exit_specs[0].stop_per_share,
            "max_hold_minutes": exit_specs[0].max_hold_minutes,
        },
        "fill_through_cents": float(args.fill_through_cents),
        "label_exit_adverse_per_share": float(args.label_exit_adverse_per_share),
        "robust_adverses_per_share": robust_adverses(args),
        "recommendation_counts": count_by(final_rows, "recommendation"),
        "feature_groups": count_by(final_rows, "feature_group"),
        "folds_scored": len(fold_summary_rows),
        "outputs": {
            "feature_audit_rows": str(rows_path),
            "feature_fold_importance": str(folds_path),
            "feature_fold_summary": str(fold_summary_path),
            "feature_stability_rows": str(stability_path),
            "feature_correlation_pairs": str(corr_path),
            "report": str(report_path),
        },
        "top_fill_importance": top_rows(final_rows, "fill_auc_drop_mean", 12),
        "top_win_importance": top_rows(final_rows, "win_primary_auc_drop_mean", 12),
        "top_combined_importance": top_rows(final_rows, "combined_importance", 16),
        "drop_or_review": [
            row
            for row in final_rows
            if str(row["recommendation"]).startswith("drop") or str(row["recommendation"]).startswith("review")
        ],
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, final_rows, correlation_rows, fold_summary_rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_feature_rows(
    labeled: pd.DataFrame,
    x_all: pd.DataFrame,
    feature_columns: list[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw = labeled[feature_columns].replace([np.inf, -np.inf], np.nan)
    for feature in feature_columns:
        values = raw[feature]
        clean = pd.to_numeric(values, errors="coerce")
        rows.append(
            {
                "feature": feature,
                "feature_group": feature_group(feature),
                "rows": int(len(values)),
                "missing_rate": float(clean.isna().mean()),
                "zero_rate": float((x_all[feature].astype(float) == 0.0).mean()),
                "unique_values": int(clean.nunique(dropna=True)),
                "mean": safe_float(clean.mean()),
                "std": safe_float(clean.std(ddof=0)),
                "min": safe_float(clean.min()),
                "p05": safe_float(clean.quantile(0.05)),
                "p50": safe_float(clean.quantile(0.50)),
                "p95": safe_float(clean.quantile(0.95)),
                "max": safe_float(clean.max()),
            }
        )
    return rows


def walk_forward_importance(
    *,
    labeled: pd.DataFrame,
    x_all: pd.DataFrame,
    dates: list[str],
    date_values: np.ndarray,
    feature_columns: list[str],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    y_fill = labeled["label_filled"].astype(int).to_numpy()
    primary_win = labeled["label_win"].astype(int).to_numpy()
    win_targets: dict[str, np.ndarray] = {"win_primary": primary_win}
    for adverse in robust_adverses(args):
        key = adverse_key(adverse)
        column = f"label_win_{key}"
        if column in labeled.columns and key != adverse_key(args.label_exit_adverse_per_share):
            win_targets[f"win_{key}"] = labeled[column].astype(int).to_numpy()

    rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(args.random_seed))
    for fold_index, test_start in enumerate(range(args.warmup_sessions, len(dates), args.test_sessions), start=1):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_mask = (date_values >= train_start) & (date_values < test_start)
        test_mask = (date_values >= test_start) & (date_values < test_end)
        filled_train_mask = train_mask & labeled["label_filled"].astype(bool).to_numpy()
        filled_test_mask = test_mask & labeled["label_filled"].astype(bool).to_numpy()
        if (
            int(train_mask.sum()) < int(args.min_train_rows)
            or int(test_mask.sum()) == 0
            or int(filled_train_mask.sum()) < int(args.min_edge_train_rows)
            or len(set(y_fill[train_mask])) < 2
        ):
            continue

        fold_summary: dict[str, Any] = {
            "fold": fold_index,
            "train_start": dates[train_start],
            "train_end": dates[test_start - 1],
            "test_start": dates[test_start],
            "test_end": dates[test_end - 1],
            "train_rows": int(train_mask.sum()),
            "filled_train_rows": int(filled_train_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "filled_test_rows": int(filled_test_mask.sum()),
            "train_fill_rate": float(y_fill[train_mask].mean()),
            "test_fill_rate": float(y_fill[test_mask].mean()),
        }

        fill_model = fit_classifier(x_all.loc[train_mask], y_fill[train_mask], args, seed=17)
        fill_eval = sampled_indices(np.where(test_mask)[0], args.importance_sample_rows, rng)
        fill_pred = fill_model.predict_proba(x_all.iloc[fill_eval])[:, 1]
        fill_auc = safe_auc(y_fill[fill_eval], fill_pred)
        fold_summary["fill_auc"] = fill_auc
        if not math.isnan(fill_auc):
            rows.extend(
                permutation_rows(
                    fold=fold_index,
                    target_name="fill",
                    model=fill_model,
                    x_eval=x_all.iloc[fill_eval],
                    y_eval=y_fill[fill_eval],
                    baseline_auc=fill_auc,
                    feature_columns=feature_columns,
                    repeats=args.permutation_repeats,
                    rng=rng,
                )
            )

        for target_name, target in win_targets.items():
            if len(set(target[filled_train_mask])) < 2 or len(set(target[filled_test_mask])) < 2:
                fold_summary[f"{target_name}_auc"] = math.nan
                continue
            model = fit_classifier(x_all.loc[filled_train_mask], target[filled_train_mask], args, seed=23)
            eval_indices = sampled_indices(np.where(filled_test_mask)[0], args.importance_sample_rows, rng)
            pred = model.predict_proba(x_all.iloc[eval_indices])[:, 1]
            auc = safe_auc(target[eval_indices], pred)
            fold_summary[f"{target_name}_auc"] = auc
            if not math.isnan(auc):
                rows.extend(
                    permutation_rows(
                        fold=fold_index,
                        target_name=target_name,
                        model=model,
                        x_eval=x_all.iloc[eval_indices],
                        y_eval=target[eval_indices],
                        baseline_auc=auc,
                        feature_columns=feature_columns,
                        repeats=args.permutation_repeats,
                        rng=rng,
                    )
                )
        fold_rows.append(fold_summary)
    return rows, fold_rows


def permutation_rows(
    *,
    fold: int,
    target_name: str,
    model: Any,
    x_eval: pd.DataFrame,
    y_eval: np.ndarray,
    baseline_auc: float,
    feature_columns: list[str],
    repeats: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for feature in feature_columns:
        drops: list[float] = []
        for _ in range(int(repeats)):
            x_perm = x_eval.copy()
            values = x_perm[feature].to_numpy(copy=True)
            rng.shuffle(values)
            x_perm[feature] = values
            perm_auc = safe_auc(y_eval, model.predict_proba(x_perm)[:, 1])
            if not math.isnan(perm_auc):
                drops.append(float(baseline_auc - perm_auc))
        rows.append(
            {
                "fold": fold,
                "target": target_name,
                "feature": feature,
                "baseline_auc": baseline_auc,
                "auc_drop_mean": safe_list_mean(drops),
                "auc_drop_min": safe_list_min(drops),
                "auc_drop_max": safe_list_max(drops),
                "repeats": int(repeats),
                "eval_rows": int(len(x_eval)),
            }
        )
    return rows


def walk_forward_stability(
    *,
    labeled: pd.DataFrame,
    feature_columns: list[str],
    dates: list[str],
    date_values: np.ndarray,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    raw = labeled[feature_columns].replace([np.inf, -np.inf], np.nan)
    rows: list[dict[str, Any]] = []
    for fold_index, test_start in enumerate(range(args.warmup_sessions, len(dates), args.test_sessions), start=1):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_mask = (date_values >= train_start) & (date_values < test_start)
        test_mask = (date_values >= test_start) & (date_values < test_end)
        if int(train_mask.sum()) < int(args.min_train_rows) or int(test_mask.sum()) == 0:
            continue
        for feature in feature_columns:
            train = pd.to_numeric(raw.loc[train_mask, feature], errors="coerce")
            test = pd.to_numeric(raw.loc[test_mask, feature], errors="coerce")
            train_clean = train.dropna()
            test_clean = test.dropna()
            train_std = float(train_clean.std(ddof=0)) if len(train_clean) else 0.0
            shift = 0.0
            if len(train_clean) and len(test_clean) and train_std > 1e-12:
                shift = abs(float(test_clean.mean()) - float(train_clean.mean())) / train_std
            rows.append(
                {
                    "fold": fold_index,
                    "feature": feature,
                    "train_start": dates[train_start],
                    "train_end": dates[test_start - 1],
                    "test_start": dates[test_start],
                    "test_end": dates[test_end - 1],
                    "train_missing_rate": float(train.isna().mean()) if len(train) else 0.0,
                    "test_missing_rate": float(test.isna().mean()) if len(test) else 0.0,
                    "train_mean": safe_float(train_clean.mean()),
                    "test_mean": safe_float(test_clean.mean()),
                    "abs_mean_shift_train_std": shift,
                    "psi": population_stability_index(train_clean, test_clean),
                }
            )
    return rows


def correlation_audit(
    x_all: pd.DataFrame,
    feature_columns: list[str],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, tuple[float, str]]]:
    frame = x_all[feature_columns]
    if len(frame) > int(args.correlation_sample_rows):
        frame = frame.sample(n=int(args.correlation_sample_rows), random_state=int(args.random_seed))
    corr = frame.corr(numeric_only=True).replace([np.inf, -np.inf], np.nan)
    rows: list[dict[str, Any]] = []
    max_corr: dict[str, tuple[float, str]] = {feature: (0.0, "") for feature in feature_columns}
    for i, left in enumerate(feature_columns):
        for right in feature_columns[i + 1 :]:
            value = corr.loc[left, right]
            if pd.isna(value):
                continue
            abs_value = abs(float(value))
            if abs_value >= 0.85:
                rows.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "correlation": float(value),
                        "abs_correlation": abs_value,
                    }
                )
            if abs_value > max_corr[left][0]:
                max_corr[left] = (abs_value, right)
            if abs_value > max_corr[right][0]:
                max_corr[right] = (abs_value, left)
    rows.sort(key=lambda row: float(row["abs_correlation"]), reverse=True)
    return rows, max_corr


def merge_feature_audit(
    *,
    feature_rows: list[dict[str, Any]],
    stability_rows: list[dict[str, Any]],
    importance_rows: list[dict[str, Any]],
    max_corr: dict[str, tuple[float, str]],
) -> list[dict[str, Any]]:
    stability_by_feature: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in stability_rows:
        stability_by_feature[str(row["feature"])].append(row)

    importance_by_feature_target: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in importance_rows:
        value = row.get("auc_drop_mean")
        if value is None or pd.isna(value):
            continue
        importance_by_feature_target[(str(row["feature"]), str(row["target"]))].append(float(value))

    targets = sorted({str(row["target"]) for row in importance_rows})
    out: list[dict[str, Any]] = []
    for row in feature_rows:
        feature = str(row["feature"])
        stability = stability_by_feature.get(feature, [])
        psi_values = [float(item["psi"]) for item in stability if not pd.isna(item.get("psi"))]
        shift_values = [
            float(item["abs_mean_shift_train_std"])
            for item in stability
            if not pd.isna(item.get("abs_mean_shift_train_std"))
        ]
        merged = dict(row)
        merged["avg_psi"] = safe_list_mean(psi_values)
        merged["max_psi"] = safe_list_max(psi_values)
        merged["avg_abs_mean_shift_train_std"] = safe_list_mean(shift_values)
        merged["max_abs_mean_shift_train_std"] = safe_list_max(shift_values)
        merged["max_abs_corr"], merged["max_abs_corr_partner"] = max_corr.get(feature, (0.0, ""))
        combined = 0.0
        for target in targets:
            values = importance_by_feature_target.get((feature, target), [])
            mean_value = safe_list_mean(values)
            merged[f"{target}_auc_drop_mean"] = mean_value
            merged[f"{target}_auc_drop_folds"] = len(values)
            if not math.isnan(mean_value):
                combined += max(0.0, mean_value)
        merged["combined_importance"] = combined
        recommendation, reason = recommend_feature(merged)
        merged["recommendation"] = recommendation
        merged["recommendation_reason"] = reason
        out.append(merged)
    out.sort(
        key=lambda row: (
            recommendation_rank(str(row["recommendation"])),
            -float(row.get("combined_importance", 0.0) or 0.0),
            str(row["feature"]),
        )
    )
    return out


def recommend_feature(row: dict[str, Any]) -> tuple[str, str]:
    feature = str(row["feature"])
    unique_values = int(row.get("unique_values", 0) or 0)
    missing_rate = float(row.get("missing_rate", 0.0) or 0.0)
    max_corr = float(row.get("max_abs_corr", 0.0) or 0.0)
    avg_psi = float(row.get("avg_psi", 0.0) or 0.0)
    combined = float(row.get("combined_importance", 0.0) or 0.0)
    if unique_values <= 1:
        return "drop_constant", "constant within the audited snapback universe"
    if missing_rate >= 0.50:
        return "review_missing", "high missing rate"
    if avg_psi >= 0.25:
        return "review_drift", "train/test population stability index is high"
    if max_corr >= 0.98 and combined < 0.002:
        return "review_redundant", "near-duplicate correlation and low permutation importance"
    if max_corr >= 0.95 and combined < 0.001:
        return "consider_drop_low_signal_redundant", "high correlation and little observed importance"
    if feature.startswith("motif_is_") and combined < 0.001:
        return "consider_drop_low_signal_motif", "motif one-hot carries little information in this source"
    if combined < -0.001:
        return "review_negative_importance", "permutation improved AUC on average"
    return "keep", "no immediate removal flag"


def recommendation_rank(value: str) -> int:
    if value.startswith("drop"):
        return 0
    if value.startswith("review"):
        return 1
    if value.startswith("consider"):
        return 2
    return 3


def feature_group(feature: str) -> str:
    if feature in {"minute", "entry_timeout_bars"}:
        return "time_order"
    if feature.startswith("motif_is_") or feature.startswith("side_is_"):
        return "categorical_source"
    if feature.startswith("qqq_path_pre60_"):
        return "qqq_pre60"
    if feature.startswith("tqqq_path_pre60_"):
        return "tqqq_pre60"
    if feature.startswith("uvxy_path_pre60_"):
        return "uvxy_pre60"
    if feature.startswith("norm_"):
        return "normalized_rth"
    if feature.startswith("qqq_"):
        return "qqq_rth"
    if feature.startswith("uvxy_"):
        return "uvxy_rth"
    if feature.startswith("x_path_"):
        return "cross_asset_pre60"
    if feature.startswith("x_"):
        return "cross_asset_rth"
    if feature.endswith("_minus_pre60_return") or feature == "rth_risk_on_minus_pre60_risk_on":
        return "rth_vs_pre60"
    return "tqqq_rth"


def population_stability_index(train: pd.Series, test: pd.Series) -> float:
    train_values = pd.to_numeric(train, errors="coerce").dropna().to_numpy(dtype=float)
    test_values = pd.to_numeric(test, errors="coerce").dropna().to_numpy(dtype=float)
    if len(train_values) < 20 or len(test_values) < 20:
        return math.nan
    if np.nanstd(train_values) <= 1e-12:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, 11)
    edges = np.unique(np.quantile(train_values, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    train_counts, _ = np.histogram(train_values, bins=edges)
    test_counts, _ = np.histogram(test_values, bins=edges)
    train_pct = np.maximum(train_counts / max(1, train_counts.sum()), 1e-6)
    test_pct = np.maximum(test_counts / max(1, test_counts.sum()), 1e-6)
    return float(np.sum((test_pct - train_pct) * np.log(test_pct / train_pct)))


def sampled_indices(indices: np.ndarray, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    if int(max_rows) <= 0 or len(indices) <= int(max_rows):
        return indices
    return np.sort(rng.choice(indices, size=int(max_rows), replace=False))


def safe_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0 or len(set(int(value) for value in y_true)) < 2:
        return math.nan
    try:
        return float(roc_auc_score(y_true, y_pred))
    except ValueError:
        return math.nan


def safe_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def safe_list_mean(values: list[float]) -> float:
    clean = [float(value) for value in values if not pd.isna(value)]
    return float(np.mean(clean)) if clean else math.nan


def safe_list_min(values: list[float]) -> float:
    clean = [float(value) for value in values if not pd.isna(value)]
    return float(np.min(clean)) if clean else math.nan


def safe_list_max(values: list[float]) -> float:
    clean = [float(value) for value in values if not pd.isna(value)]
    return float(np.max(clean)) if clean else math.nan


def count_by(rows: list[dict[str, Any]], column: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        key = str(row.get(column, ""))
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def top_rows(rows: list[dict[str, Any]], column: str, limit: int) -> list[dict[str, Any]]:
    clean = [row for row in rows if not pd.isna(row.get(column))]
    clean.sort(key=lambda row: float(row.get(column, 0.0) or 0.0), reverse=True)
    keep_columns = [
        "feature",
        "feature_group",
        column,
        "combined_importance",
        "avg_psi",
        "max_abs_corr",
        "max_abs_corr_partner",
        "recommendation",
    ]
    return [{key: row.get(key) for key in keep_columns} for row in clean[:limit]]


def write_report(
    path: Path,
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    corr_rows: list[dict[str, Any]],
    fold_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# TQQQ Snapback Feature Audit",
        "",
        "## Scope",
        "",
        f"- order universe: `{summary['order_universe']}`",
        f"- rows: {summary['order_rows']:,}; features: {summary['feature_count']}",
        f"- sessions: {summary['first_session']} -> {summary['last_session']}; split date: {summary['split_date']}",
        (
            "- exit label: "
            f"target ${summary['exit']['target_per_share']:.2f}, "
            f"stop ${summary['exit']['stop_per_share']:.2f}, "
            f"hold {summary['exit']['max_hold_minutes']}m"
        ),
        f"- fill-through: {summary['fill_through_cents']:.1f}c; primary adverse: ${summary['label_exit_adverse_per_share']:.2f}/share",
        f"- robust adverse labels audited: {summary['robust_adverses_per_share']}",
        "",
        "## Recommendation Counts",
        "",
    ]
    for key, value in summary["recommendation_counts"].items():
        lines.append(f"- {key}: {value}")

    lines.extend(["", "## Top Combined Importance", ""])
    append_feature_table(lines, summary["top_combined_importance"], "combined_importance")
    lines.extend(["", "## Top Fill Importance", ""])
    append_feature_table(lines, summary["top_fill_importance"], "fill_auc_drop_mean")
    lines.extend(["", "## Top Primary Win Importance", ""])
    append_feature_table(lines, summary["top_win_importance"], "win_primary_auc_drop_mean")

    flagged = [
        row
        for row in rows
        if str(row["recommendation"]).startswith(("drop", "review", "consider"))
    ][:30]
    lines.extend(["", "## Drop / Review Candidates", ""])
    if flagged:
        lines.append("| feature | recommendation | reason | combined | avg psi | max corr | partner |")
        lines.append("|---|---|---|---:|---:|---:|---|")
        for row in flagged:
            lines.append(
                "| "
                f"`{row['feature']}` | {row['recommendation']} | {row['recommendation_reason']} | "
                f"{safe_fmt(row.get('combined_importance'))} | {safe_fmt(row.get('avg_psi'))} | "
                f"{safe_fmt(row.get('max_abs_corr'))} | `{row.get('max_abs_corr_partner', '')}` |"
            )
    else:
        lines.append("No immediate drop/review candidates.")

    lines.extend(["", "## High Correlations", ""])
    if corr_rows:
        lines.append("| feature A | feature B | corr |")
        lines.append("|---|---|---:|")
        for row in corr_rows[:20]:
            lines.append(f"| `{row['feature_a']}` | `{row['feature_b']}` | {float(row['correlation']):.3f} |")
    else:
        lines.append("No absolute pairwise correlation >= 0.85.")

    lines.extend(["", "## Fold AUC", ""])
    if fold_rows:
        lines.append("| fold | test | fill auc | win primary auc | filled test rows |")
        lines.append("|---:|---|---:|---:|---:|")
        for row in fold_rows:
            lines.append(
                "| "
                f"{row['fold']} | {row['test_start']} -> {row['test_end']} | "
                f"{safe_fmt(row.get('fill_auc'))} | {safe_fmt(row.get('win_primary_auc'))} | "
                f"{row['filled_test_rows']} |"
            )
    else:
        lines.append("No fold passed the minimum train/test checks.")

    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            "- Permutation importance is computed only on later test folds; training labels use future path, but test features do not.",
            "- `drop_constant` means constant within this audited snapback universe, not necessarily constant in every possible source.",
            "- Correlation and low-importance flags are not automatic deletions; they identify candidates for the next controlled re-scan.",
            "",
            "## Outputs",
            "",
        ]
    )
    for key, value in summary["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_feature_table(lines: list[str], rows: list[dict[str, Any]], importance_column: str) -> None:
    if not rows:
        lines.append("No rows.")
        return
    lines.append("| feature | group | importance | combined | avg psi | max corr | recommendation |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for row in rows:
        lines.append(
            "| "
            f"`{row['feature']}` | {row['feature_group']} | {safe_fmt(row.get(importance_column))} | "
            f"{safe_fmt(row.get('combined_importance'))} | {safe_fmt(row.get('avg_psi'))} | "
            f"{safe_fmt(row.get('max_abs_corr'))} | {row.get('recommendation')} |"
        )


def safe_fmt(value: Any) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.4f}"


if __name__ == "__main__":
    raise SystemExit(main())
