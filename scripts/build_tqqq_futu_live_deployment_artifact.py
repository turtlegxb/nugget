#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = (
    ROOT_DIR
    / "data/research/tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1"
)
DEFAULT_OUT = DEFAULT_RUN_DIR / "futu_live_deployment_artifact.json"
DEFAULT_PROFILE = "sq0.882_wq0.300_eq0.300_mfq0.400_maq0.520"
DEFAULT_EXIT_KEY = "pctclip_t0.0088_s0.0060_h8_tclip0.40-0.85_sclip0.25-0.55"
DEFAULT_STRATEGY_ID = "tqqq_smc_pctclip0088_baseline"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the current TQQQ live deployment artifact used by the Futu sub runner."
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--profile-key", default=DEFAULT_PROFILE)
    parser.add_argument("--exit-key", default=DEFAULT_EXIT_KEY)
    parser.add_argument("--strategy-id", default=DEFAULT_STRATEGY_ID)
    parser.add_argument("--soft-feature", default="")
    parser.add_argument("--soft-quantile", type=float, default=0.50)
    parser.add_argument("--soft-low-scale", type=float, default=1.0)
    return parser.parse_args()


def first_existing(paths: list[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError(paths[0])


def to_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(out):
        return None
    return out


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir
    summary_path = run_dir / "multiobjective_summary.json"
    fold_path = run_dir / "multiobjective_fold_audit.csv"
    top_orders_path = run_dir / "multiobjective_top_orders.csv"
    order_universe_path = run_dir / "multiobjective_order_universe.csv"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    if not fold_path.exists():
        raise FileNotFoundError(fold_path)
    if not top_orders_path.exists():
        raise FileNotFoundError(top_orders_path)
    if not order_universe_path.exists():
        raise FileNotFoundError(order_universe_path)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    feature_columns = list(summary.get("feature_columns", []))
    if not feature_columns:
        raise ValueError(f"No feature_columns in {summary_path}")

    fold_audit = pd.read_csv(fold_path)
    fold_mask = fold_audit["profile_key"].astype(str).eq(str(args.profile_key))
    if "exit_key" in fold_audit.columns:
        fold_mask &= fold_audit["exit_key"].astype(str).eq(str(args.exit_key))
    folds = fold_audit.loc[fold_mask].copy()
    if folds.empty:
        raise ValueError(f"No fold rows for profile={args.profile_key} exit={args.exit_key}")
    folds = folds.sort_values("fold").reset_index(drop=True)

    top_orders = pd.read_csv(top_orders_path)
    top_orders["session_date"] = top_orders["session_date"].astype(str)
    if "multiobjective_profile" in top_orders.columns:
        top_orders = top_orders[top_orders["multiobjective_profile"].astype(str).eq(str(args.profile_key))].copy()
    if top_orders.empty:
        raise ValueError(f"No top orders for profile={args.profile_key}")

    soft_enabled = bool(str(args.soft_feature).strip()) and float(args.soft_low_scale) < 1.0 - 1e-12
    soft_key = (
        f"{args.soft_feature}_low_q{float(args.soft_quantile):.2f}_scale{float(args.soft_low_scale):.2f}"
        if soft_enabled
        else "baseline_no_soft_throttle"
    )
    soft_by_fold: dict[int, dict[str, Any]] = {}
    for _, fold in folds.iterrows():
        fold_id = int(fold["fold"])
        train_start = str(fold["train_start"])
        train_end = str(fold["train_end"])
        train_values = 0
        threshold = None
        if soft_enabled:
            if str(args.soft_feature) not in top_orders.columns:
                raise ValueError(f"Top orders missing soft feature {args.soft_feature}")
            train_orders = top_orders[top_orders["session_date"].between(train_start, train_end)].copy()
            values = pd.to_numeric(train_orders[str(args.soft_feature)], errors="coerce").dropna()
            train_values = int(len(values))
            threshold = float(values.quantile(float(args.soft_quantile))) if len(values) else None
        soft_by_fold[fold_id] = {
            "enabled": bool(soft_enabled),
            "key": soft_key,
            "feature": str(args.soft_feature),
            "quantile": float(args.soft_quantile),
            "threshold": threshold,
            "low_scale": float(args.soft_low_scale),
            "else_scale": 1.0,
            "train_values": train_values,
            "train_start": train_start,
            "train_end": train_end,
        }

    usecols = ["motif", "side", "variant", "base_key", "minute"]
    order_universe = pd.read_csv(order_universe_path, usecols=usecols)
    order_universe = order_universe[
        (order_universe["motif"].astype(str) == "snapback_limit")
        & (order_universe["side"].astype(str) == "long")
    ].copy()
    allowed_base_keys = sorted(order_universe["base_key"].dropna().astype(str).unique().tolist())
    allowed_variants = sorted(order_universe["variant"].dropna().astype(str).unique().tolist())
    order_universe["_minute"] = pd.to_numeric(order_universe["minute"], errors="coerce").round().astype("Int64")
    allowed_minutes_by_base = {
        str(base_key): sorted(int(value) for value in group["_minute"].dropna().unique().tolist())
        for base_key, group in order_universe.groupby("base_key", sort=True)
    }

    fold_records = []
    threshold_columns = [
        "score_threshold",
        "win_threshold",
        "ev_threshold",
        "mfe_threshold",
        "mae_threshold",
        "win_upper_threshold",
    ]
    for _, row in folds.iterrows():
        fold_id = int(row["fold"])
        thresholds = {
            name.replace("_threshold", ""): to_float(row.get(name))
            for name in threshold_columns
            if name in row and to_float(row.get(name)) is not None
        }
        fold_records.append(
            {
                "fold": fold_id,
                "train_start": str(row["train_start"]),
                "train_end": str(row["train_end"]),
                "test_start": str(row["test_start"]),
                "test_end": str(row["test_end"]),
                "thresholds": thresholds,
                "soft_throttle": soft_by_fold.get(fold_id, {}),
                "selected_orders": int(row.get("selected_orders", 0)),
                "selected_before_dedupe": int(row.get("selected_before_dedupe", 0)),
            }
        )

    artifact = {
        "artifact_type": "tqqq_futu_live_deployment_artifact",
        "version": 1,
        "created_from": {
            "run_dir": str(run_dir),
            "summary": str(summary_path),
            "fold_audit": str(fold_path),
            "top_orders": str(top_orders_path),
            "order_universe": str(order_universe_path),
        },
        "strategy_id": str(args.strategy_id),
        "profile_key": str(args.profile_key),
        "exit_key": str(args.exit_key),
        "feature_columns": feature_columns,
        "soft_throttle": {
            "enabled": bool(soft_enabled),
            "key": soft_key,
            "feature": str(args.soft_feature),
            "quantile": float(args.soft_quantile),
            "low_scale": float(args.soft_low_scale),
            "else_scale": 1.0,
        },
        "model_args": {
            "fill_through_cents": 1.0,
            "label_exit_adverse_per_share": float(summary.get("audit", {}).get("label_exit_adverse_per_share", 0.08)),
            "max_iter": 100,
            "learning_rate": 0.045,
            "max_leaf_nodes": 12,
            "min_samples_leaf": 160,
            "l2": 0.10,
            "win_gate_direction": "keep_above",
            "ev_gate_direction": "keep_above",
            "mfe_gate_direction": "keep_above",
            "mae_gate_direction": "keep_below",
        },
        "execution": {
            "selected_order_output": "pre_execution_selected_orders",
            "default_execution_policy": "best-score-per-signal",
            "limit_signal_submit_lag_minutes": 1,
            "position_sizing": "full_size_baseline" if not soft_enabled else "fold_local_soft_throttle",
        },
        "allowed_universe": {
            "motif": "snapback_limit",
            "side": "long",
            "base_key_count": len(allowed_base_keys),
            "variant_count": len(allowed_variants),
            "base_keys": allowed_base_keys,
            "variants": allowed_variants,
            "allowed_minutes_by_base": allowed_minutes_by_base,
        },
        "folds": fold_records,
        "no_lookahead_contract": {
            "historical_replay_uses_matching_fold_train_window": True,
            "future_deployment_must_train_only_through_freeze_or_prior_session": True,
            "thresholds_loaded_from_train_fold_artifact": True,
            "soft_throttle_threshold_loaded_from_train_selected_orders": True,
            "same_day_best_score_or_quota": False,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path = args.out.with_suffix(".md")
    report = [
        "# TQQQ Futu Live Deployment Artifact",
        "",
        f"- artifact: `{args.out}`",
        f"- profile: `{args.profile_key}`",
        f"- exit: `{args.exit_key}`",
        f"- strategy_id: `{args.strategy_id}`",
        f"- feature columns: `{len(feature_columns)}`",
        f"- folds: `{len(fold_records)}`",
        f"- allowed base keys: `{len(allowed_base_keys)}`",
        f"- allowed variants: `{len(allowed_variants)}`",
        f"- soft throttle: `{soft_key}`",
        "",
        "This artifact fixes the live runner to the current research contract: fold-aware train windows, train-only gate thresholds, feature schema, allowed order universe, and fold-local soft-throttle thresholds.",
    ]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"artifact": str(args.out), "report": str(report_path), "folds": len(fold_records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
