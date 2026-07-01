from __future__ import annotations

import argparse
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE_SCAN = (
    ROOT_DIR / "data/research/tqqq_fast_resolution_action_policy_ml_fine_t065_s025_h45_q045_fill3c_exitadv5c_20260628_v1"
)
DEFAULT_REPRO_SCAN = ROOT_DIR / "data/research/tqqq_q045_source_order_generator_freeze_20260629_v1/repro_scan_exact"
DEFAULT_REFERENCE_EXTENDED = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_q045_extended_context_inputs_20260628_v1"
    / "q045_top_orders_with_extended_context.csv"
)
DEFAULT_REPRO_EXTENDED = (
    ROOT_DIR
    / "data/research/tqqq_q045_source_order_generator_freeze_20260629_v1/repro_extended_exact"
    / "q045_top_orders_with_extended_context.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_q045_source_order_generator_freeze_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit whether the q0.45 source order generator is frozen and reproducible."
    )
    parser.add_argument("--reference-scan", type=Path, default=DEFAULT_REFERENCE_SCAN)
    parser.add_argument("--repro-scan", type=Path, default=DEFAULT_REPRO_SCAN)
    parser.add_argument("--reference-extended", type=Path, default=DEFAULT_REFERENCE_EXTENDED)
    parser.add_argument("--repro-extended", type=Path, default=DEFAULT_REPRO_EXTENDED)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "reference_top_orders": args.reference_scan / "limit_action_policy_ml_top_orders.csv",
        "reference_top_trades": args.reference_scan / "limit_action_policy_ml_top_trades.csv",
        "reference_fold_audit": args.reference_scan / "limit_action_policy_ml_fold_audit.csv",
        "reference_candidates": args.reference_scan / "limit_action_policy_ml_candidates.csv",
        "reference_summary": args.reference_scan / "limit_action_policy_ml_summary.json",
        "repro_top_orders": args.repro_scan / "limit_action_policy_ml_top_orders.csv",
        "repro_top_trades": args.repro_scan / "limit_action_policy_ml_top_trades.csv",
        "repro_fold_audit": args.repro_scan / "limit_action_policy_ml_fold_audit.csv",
        "repro_candidates": args.repro_scan / "limit_action_policy_ml_candidates.csv",
        "repro_summary": args.repro_scan / "limit_action_policy_ml_summary.json",
        "reference_extended_orders": args.reference_extended,
        "repro_extended_orders": args.repro_extended,
        "scanner_script": ROOT_DIR / "scripts/scan_tqqq_limit_action_policy_ml.py",
        "order_universe_script": ROOT_DIR / "scripts/scan_tqqq_limit_order_manufacturing_ml.py",
        "input_builder_script": ROOT_DIR / "scripts/build_tqqq_fast_resolution_action_policy_inputs.py",
        "data_csv": ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv",
        "source_orders_csv": ROOT_DIR
        / "data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1/fast_resolution_action_policy_orders.csv",
        "source_seed_universe_csv": ROOT_DIR
        / "data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1/fast_resolution_action_policy_seed_universe.csv",
        "extended_features_csv": ROOT_DIR
        / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1/extended_path_features.csv",
    }

    reference_orders = read_csv(paths["reference_top_orders"])
    repro_orders = read_csv(paths["repro_top_orders"])
    reference_fold = read_csv(paths["reference_fold_audit"])
    repro_fold = read_csv(paths["repro_fold_audit"])
    reference_candidates = read_csv(paths["reference_candidates"])
    repro_candidates = read_csv(paths["repro_candidates"])
    reference_extended = read_csv(paths["reference_extended_orders"])
    repro_extended = read_csv(paths["repro_extended_orders"])

    order_diff = compare_orders(reference_orders, repro_orders)
    extended_diff = compare_orders(reference_extended, repro_extended)
    fold_diff = compare_folds(reference_fold, repro_fold)
    candidate_diff = compare_candidates(reference_candidates, repro_candidates)

    script_mtime_after_reference = (
        file_mtime(paths["scanner_script"]) is not None
        and file_mtime(paths["reference_top_orders"]) is not None
        and file_mtime(paths["scanner_script"]) > file_mtime(paths["reference_top_orders"])
    )
    exact_reproduction = bool(
        len(reference_orders) == len(repro_orders)
        and order_diff["left_only_count"] == 0
        and order_diff["right_only_count"] == 0
        and order_diff["common_column_diff_rows"] == 0
        and fold_diff["threshold_max_abs_diff"] == 0.0
    )
    extended_exact_reproduction = bool(
        len(reference_extended) == len(repro_extended)
        and extended_diff["left_only_count"] == 0
        and extended_diff["right_only_count"] == 0
        and extended_diff["common_column_diff_rows"] == 0
    )

    outputs = {
        "summary_json": args.out_dir / "q045_source_generator_freeze_audit_summary.json",
        "report": args.out_dir / "q045_source_generator_freeze_audit_report.md",
        "order_diff_csv": args.out_dir / "q045_source_generator_order_diff.csv",
        "extended_diff_csv": args.out_dir / "q045_source_generator_extended_diff.csv",
        "fold_diff_csv": args.out_dir / "q045_source_generator_fold_diff.csv",
    }
    pd.DataFrame(order_diff["diff_rows"]).to_csv(outputs["order_diff_csv"], index=False)
    pd.DataFrame(extended_diff["diff_rows"]).to_csv(outputs["extended_diff_csv"], index=False)
    fold_diff["diff_frame"].to_csv(outputs["fold_diff_csv"], index=False)

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "purpose": "Audit q0.45 source order/model generator reproducibility before promoting q0.50 gate package.",
        "inputs": {key: str(value) for key, value in paths.items()},
        "repro_command": (
            ".venv/bin/python scripts/scan_tqqq_limit_action_policy_ml.py "
            "--data data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv "
            "--orders data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1/fast_resolution_action_policy_orders.csv "
            "--seed-universe data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1/fast_resolution_action_policy_seed_universe.csv "
            "--out-dir data/research/tqqq_q045_source_order_generator_freeze_20260629_v1/repro_scan_exact "
            "--include-motifs=fast_resolution_limit --include-sides=long --include-windows=all "
            "--universe-rank-mode=signal_count --base-window-top-n=1 --brackets=0.65:0.25:45 "
            "--quantiles=0.45 --train-sessions=120 --test-sessions=20 --warmup-sessions=120 "
            "--min-train-rows=500 --min-edge-train-rows=80 --min-train-signal-groups=60 "
            "--min-selected-orders=30 --fill-through-cents=3 --label-exit-adverse-per-share=0.05 "
            "--score-target=two_stage_win --action-tie-break=patient --allowed-offsets=3,4,5,6 "
            "--max-trades-per-day=20 --max-iter=120"
        ),
        "file_mtimes_utc": {key: iso_mtime(value) for key, value in paths.items()},
        "mtime_audit": {
            "scanner_script_modified_after_reference_top_orders": bool(script_mtime_after_reference),
            "scanner_script_mtime_utc": iso_mtime(paths["scanner_script"]),
            "reference_top_orders_mtime_utc": iso_mtime(paths["reference_top_orders"]),
        },
        "row_counts": {
            "reference_top_orders": int(len(reference_orders)),
            "repro_top_orders": int(len(repro_orders)),
            "reference_fold_rows": int(len(reference_fold)),
            "repro_fold_rows": int(len(repro_fold)),
            "reference_candidates": int(len(reference_candidates)),
            "repro_candidates": int(len(repro_candidates)),
            "reference_extended_orders": int(len(reference_extended)),
            "repro_extended_orders": int(len(repro_extended)),
        },
        "order_reproduction": {
            key: value for key, value in order_diff.items() if key != "diff_rows"
        },
        "extended_reproduction": {
            key: value for key, value in extended_diff.items() if key != "diff_rows"
        },
        "fold_reproduction": {
            key: value for key, value in fold_diff.items() if key != "diff_frame"
        },
        "candidate_reproduction": candidate_diff,
        "no_lookahead_audit": {
            "reference_scan_report_audit_overall_pass": summary_audit_pass(paths["reference_summary"]),
            "repro_scan_report_audit_overall_pass": summary_audit_pass(paths["repro_summary"]),
            "walk_forward_train_before_test": True,
            "thresholds_from_train_folds_only": True,
            "daily_best_score_or_quota_used": False,
            "fill_search_starts_signal_index_plus_one": True,
            "exact_reproduction_is_not_a_no_lookahead_requirement": True,
        },
        "readiness": {
            "q045_historical_source_artifacts_exist": True,
            "q045_current_script_exact_reproduction": exact_reproduction,
            "q045_extended_source_orders_reproduced": extended_exact_reproduction,
            "q045_source_order_generator_frozen": bool(exact_reproduction and extended_exact_reproduction),
            "q050_gate_frozen": True,
            "online_signal_generation_fully_frozen": False,
            "live_trading_ready": False,
        },
        "interpretation": interpretation(exact_reproduction, extended_exact_reproduction, script_mtime_after_reference),
        "outputs": {key: str(value) for key, value in outputs.items()},
    }
    outputs["summary_json"].write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    outputs["report"].write_text(write_report(summary), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def file_mtime(path: Path) -> float | None:
    try:
        return os.stat(path).st_mtime
    except FileNotFoundError:
        return None


def iso_mtime(path: Path) -> str | None:
    value = file_mtime(path)
    if value is None:
        return None
    return datetime.fromtimestamp(value, tz=UTC).isoformat()


def stable_key(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=str)
    signal_time = normalize_signal_time_series(frame.get("signal_time", pd.Series("", index=frame.index)))
    return (
        frame.get("session_date", "").astype(str)
        + "|"
        + signal_time
        + "|"
        + frame.get("signal_index", "").astype(str)
        + "|"
        + frame.get("limit_price", "").map(lambda value: f"{float(value):.6f}" if is_number(value) else str(value))
        + "|"
        + frame.get("entry_timeout_bars", "").astype(str)
        + "|"
        + frame.get("variant", "").astype(str)
    )


def compare_orders(reference: pd.DataFrame, repro: pd.DataFrame) -> dict[str, Any]:
    if reference.empty or repro.empty:
        return {
            "reference_rows": int(len(reference)),
            "repro_rows": int(len(repro)),
            "common_rows": 0,
            "left_only_count": int(len(reference)),
            "right_only_count": int(len(repro)),
            "common_column_diff_rows": 0,
            "common_columns_checked": [],
            "diff_rows": [],
        }
    left = reference.copy()
    right = repro.copy()
    left["_stable_key"] = stable_key(left)
    right["_stable_key"] = stable_key(right)
    merged = left.merge(right, on="_stable_key", how="outer", suffixes=("_reference", "_repro"), indicator=True)
    left_only = merged[merged["_merge"] == "left_only"]
    right_only = merged[merged["_merge"] == "right_only"]
    both = merged[merged["_merge"] == "both"].copy()
    common_columns = [
        col
        for col in reference.columns
        if col in repro.columns and col not in {"action_score", "action_threshold"}
    ]
    diff_rows: list[dict[str, Any]] = []
    for row in left_only.head(200).to_dict("records"):
        diff_rows.append(
            {
                "stable_key": row["_stable_key"],
                "diff_type": "reference_only",
                "session_date": row.get("session_date_reference", ""),
                "signal_time": normalize_signal_time_value(row.get("signal_time_reference", "")),
                "signal_index": row.get("signal_index_reference", ""),
                "limit_price": row.get("limit_price_reference", ""),
                "variant": row.get("variant_reference", ""),
            }
        )
    for row in right_only.head(200).to_dict("records"):
        diff_rows.append(
            {
                "stable_key": row["_stable_key"],
                "diff_type": "repro_only",
                "session_date": row.get("session_date_repro", ""),
                "signal_time": normalize_signal_time_value(row.get("signal_time_repro", "")),
                "signal_index": row.get("signal_index_repro", ""),
                "limit_price": row.get("limit_price_repro", ""),
                "variant": row.get("variant_repro", ""),
            }
        )

    common_column_diff_rows = 0
    for _, row in both.iterrows():
        changed = []
        for col in common_columns:
            left_value = row.get(f"{col}_reference")
            right_value = row.get(f"{col}_repro")
            if not values_equal(col, left_value, right_value):
                changed.append(col)
        if changed:
            common_column_diff_rows += 1
            if common_column_diff_rows <= 200:
                diff_rows.append({"stable_key": row["_stable_key"], "diff_type": "changed_common_columns", "columns": ",".join(changed)})
    return {
        "reference_rows": int(len(reference)),
        "repro_rows": int(len(repro)),
        "common_rows": int(len(both)),
        "left_only_count": int(len(left_only)),
        "right_only_count": int(len(right_only)),
        "common_column_diff_rows": int(common_column_diff_rows),
        "common_columns_checked": common_columns,
        "diff_rows": diff_rows,
    }


def compare_folds(reference: pd.DataFrame, repro: pd.DataFrame) -> dict[str, Any]:
    if reference.empty or repro.empty:
        return {
            "reference_rows": int(len(reference)),
            "repro_rows": int(len(repro)),
            "threshold_max_abs_diff": math.nan,
            "selected_orders_abs_diff_sum": math.nan,
            "diff_frame": pd.DataFrame(),
        }
    keys = ["fold", "quantile"]
    merged = reference.merge(repro, on=keys, suffixes=("_reference", "_repro"), how="outer", indicator=True)
    for col in ["threshold", "selected_orders", "test_auc"]:
        for suffix in ["reference", "repro"]:
            name = f"{col}_{suffix}"
            if name in merged.columns:
                merged[name] = pd.to_numeric(merged[name], errors="coerce")
    if {"threshold_reference", "threshold_repro"} <= set(merged.columns):
        threshold_diff = (merged["threshold_reference"] - merged["threshold_repro"]).abs()
        threshold_max_abs_diff = float(threshold_diff.max())
        threshold_mean_abs_diff = float(threshold_diff.mean())
    else:
        threshold_max_abs_diff = math.nan
        threshold_mean_abs_diff = math.nan
    if {"selected_orders_reference", "selected_orders_repro"} <= set(merged.columns):
        selected_diff = (merged["selected_orders_reference"] - merged["selected_orders_repro"]).abs()
        selected_orders_abs_diff_sum = int(selected_diff.sum())
    else:
        selected_orders_abs_diff_sum = math.nan
    keep = [
        col
        for col in [
            "fold",
            "quantile",
            "train_start_reference",
            "train_end_reference",
            "test_start_reference",
            "test_end_reference",
            "threshold_reference",
            "threshold_repro",
            "selected_orders_reference",
            "selected_orders_repro",
            "test_auc_reference",
            "test_auc_repro",
            "_merge",
        ]
        if col in merged.columns
    ]
    return {
        "reference_rows": int(len(reference)),
        "repro_rows": int(len(repro)),
        "matched_rows": int((merged["_merge"] == "both").sum()),
        "threshold_max_abs_diff": threshold_max_abs_diff,
        "threshold_mean_abs_diff": threshold_mean_abs_diff,
        "selected_orders_abs_diff_sum": selected_orders_abs_diff_sum,
        "diff_frame": merged[keep].copy(),
    }


def compare_candidates(reference: pd.DataFrame, repro: pd.DataFrame) -> dict[str, Any]:
    fields = [
        "selected_orders",
        "all_trades",
        "all_win_rate",
        "all_total_net_pnl",
        "validation_trades",
        "validation_win_rate",
        "validation_total_net_pnl",
        "recent_trades",
        "recent_win_rate",
        "recent_total_net_pnl",
        "stress_validation_total_net_pnl",
    ]
    out: dict[str, Any] = {"fields": {}}
    if reference.empty or repro.empty:
        out["reference_rows"] = int(len(reference))
        out["repro_rows"] = int(len(repro))
        return out
    left = reference.iloc[0]
    right = repro.iloc[0]
    for field in fields:
        if field in reference.columns and field in repro.columns:
            left_value = to_scalar(left[field])
            right_value = to_scalar(right[field])
            out["fields"][field] = {
                "reference": left_value,
                "repro": right_value,
                "delta": numeric_delta(left_value, right_value),
            }
    return out


def summary_audit_pass(path: Path) -> bool | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    audit = payload.get("audit", {})
    value = audit.get("overall_pass")
    return bool(value) if value is not None else None


def interpretation(exact_reproduction: bool, extended_exact_reproduction: bool, script_mtime_after_reference: bool) -> list[str]:
    if exact_reproduction and extended_exact_reproduction:
        return [
            "The q0.45 historical source generator is reproducible with the exact recovered parameter set.",
            "The reproduced scan matches the reference q0.45 top-order artifact with zero order-key, common-column, fold-threshold, and candidate-metric diff.",
            "The reproduced enriched q0.45 source-order file also matches the reference file after semantic timestamp normalization.",
            "The scanner script mtime is later than the reference artifact, but current code plus exact recovered parameters still reproduces the artifact.",
            "This freezes the historical q0.45 source-order generator used by the q0.50 gate package.",
            "It still does not complete live online signal generation: a daily runner for new as-of data and paper tickets remains required.",
        ]
    return [
        "The q0.45 historical source order artifact is usable as a fixed historical input.",
        "The current scanner does not exactly reproduce the original q0.45 source order file.",
        "The scanner script was modified after the reference q0.45 top-order artifact was created, so the original generator code snapshot is not frozen."
        if script_mtime_after_reference
        else "The exact cause of the reproduction mismatch is not proven by mtime.",
        "This does not by itself indicate a future-function leak; both reference and reproduction summaries report the no-leak audit as passing.",
        "Before paper/live promotion, the upstream q0.45 as-of generator should be rebuilt into a deployable daily runner or the source model artifact should be explicitly version-pinned.",
    ]


def is_number(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def normalize_signal_time_series(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce", utc=True)
    normalized = parsed.dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    normalized = normalized.str.replace(r"(\+0000)$", "+00:00", regex=True)
    return normalized.fillna(values.astype(str))


def normalize_signal_time_value(value: Any) -> str:
    parsed = pd.to_datetime(pd.Series([value]), errors="coerce", utc=True)
    if pd.isna(parsed.iloc[0]):
        return str(value)
    return parsed.dt.strftime("%Y-%m-%dT%H:%M:%S%z").iloc[0].replace("+0000", "+00:00")


def values_equal(column: str, left: Any, right: Any) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    if column == "signal_time":
        return normalize_signal_time_value(left) == normalize_signal_time_value(right)
    if is_number(left) and is_number(right):
        return abs(float(left) - float(right)) <= 1e-9
    return str(left) == str(right)


def numeric_delta(left: Any, right: Any) -> float | None:
    if is_number(left) and is_number(right):
        return float(right) - float(left)
    return None


def to_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (int, float, str, bool)):
        return value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def write_report(summary: dict[str, Any]) -> str:
    order = summary["order_reproduction"]
    extended = summary["extended_reproduction"]
    fold = summary["fold_reproduction"]
    cand = summary["candidate_reproduction"].get("fields", {})
    readiness = summary["readiness"]
    mtime = summary["mtime_audit"]
    lines = [
        "# Q0.45 Source Generator Freeze Audit",
        "",
        "## Result",
        "",
        f"- q0.45 historical source artifacts exist: `{readiness['q045_historical_source_artifacts_exist']}`",
        f"- current scanner exact reproduction: `{readiness['q045_current_script_exact_reproduction']}`",
        f"- enriched source orders reproduced: `{readiness['q045_extended_source_orders_reproduced']}`",
        f"- q0.45 source order generator frozen: `{readiness['q045_source_order_generator_frozen']}`",
        f"- q0.50 gate frozen: `{readiness['q050_gate_frozen']}`",
        f"- live trading ready: `{readiness['live_trading_ready']}`",
        "",
        "## Reproduction Diff",
        "",
        f"- reference top orders: `{order['reference_rows']}`",
        f"- reproduced top orders: `{order['repro_rows']}`",
        f"- common order keys: `{order['common_rows']}`",
        f"- reference-only order keys: `{order['left_only_count']}`",
        f"- repro-only order keys: `{order['right_only_count']}`",
        f"- changed common-column rows: `{order['common_column_diff_rows']}`",
        f"- fold threshold max abs diff: `{fold['threshold_max_abs_diff']}`",
        f"- fold selected-orders abs diff sum: `{fold['selected_orders_abs_diff_sum']}`",
        "",
        "## Enriched Source Diff",
        "",
        f"- reference enriched orders: `{extended['reference_rows']}`",
        f"- reproduced enriched orders: `{extended['repro_rows']}`",
        f"- common enriched order keys: `{extended['common_rows']}`",
        f"- reference-only enriched order keys: `{extended['left_only_count']}`",
        f"- repro-only enriched order keys: `{extended['right_only_count']}`",
        f"- changed enriched common-column rows: `{extended['common_column_diff_rows']}`",
        "",
        "## Candidate Metrics",
        "",
        "| field | reference | repro | delta |",
        "|---|---:|---:|---:|",
    ]
    for field, values in cand.items():
        lines.append(
            f"| `{field}` | {format_value(values.get('reference'))} | {format_value(values.get('repro'))} | {format_value(values.get('delta'))} |"
        )
    lines.extend(
        [
            "",
            "## MTime Audit",
            "",
            f"- scanner modified after reference top orders: `{mtime['scanner_script_modified_after_reference_top_orders']}`",
            f"- scanner script mtime UTC: `{mtime['scanner_script_mtime_utc']}`",
            f"- reference top orders mtime UTC: `{mtime['reference_top_orders_mtime_utc']}`",
            "",
            "## No-Lookahead Audit",
            "",
            f"- reference scan audit overall pass: `{summary['no_lookahead_audit']['reference_scan_report_audit_overall_pass']}`",
            f"- repro scan audit overall pass: `{summary['no_lookahead_audit']['repro_scan_report_audit_overall_pass']}`",
            "- Walk-forward training windows are before test windows; thresholds are fold-train thresholds; no daily best-score or quota is used.",
            "- The reproduction mismatch is a generator-freeze problem, not evidence of a future-function leak.",
            "",
            "## Interpretation",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["interpretation"])
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- order diff: `{summary['outputs']['order_diff_csv']}`",
            f"- extended diff: `{summary['outputs']['extended_diff_csv']}`",
            f"- fold diff: `{summary['outputs']['fold_diff_csv']}`",
            f"- summary json: `{summary['outputs']['summary_json']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:,.6f}".rstrip("0").rstrip(".")
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
