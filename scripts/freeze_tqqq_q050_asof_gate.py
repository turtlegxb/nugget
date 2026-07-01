from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_q045_extended_context_inputs_20260628_v1"
    / "q045_top_orders_with_extended_context.csv"
)
DEFAULT_REFERENCE_Q050 = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_action_score_nested_gate_20260629_v1"
    / "fixed_action_score_high_q0.50_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_action_score_q050_asof_gate_freeze_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze q0.50 action-score gate as an as-of wrapper over the q0.45 source order stream."
    )
    parser.add_argument("--source-orders", type=Path, default=DEFAULT_SOURCE_ORDERS)
    parser.add_argument("--reference-q050", type=Path, default=DEFAULT_REFERENCE_Q050)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--quantile", type=float, default=0.50)
    parser.add_argument("--min-train-orders", type=int, default=30)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    source = load_orders(args.source_orders)
    reference = load_orders(args.reference_q050)
    decisions = build_gate_decisions(source, quantile=float(args.quantile), min_train_orders=int(args.min_train_orders))
    kept_keys = set(decisions.loc[decisions["gate_pass"], "stable_key"].astype(str))
    frozen = source.loc[source["stable_key"].isin(kept_keys)].drop(columns=["stable_key"]).copy()

    outputs = {
        "frozen_orders_csv": args.out_dir / "q050_asof_gate_orders.csv",
        "gate_decisions_csv": args.out_dir / "q050_asof_gate_decisions.csv",
        "thresholds_csv": args.out_dir / "q050_asof_gate_thresholds.csv",
        "diff_csv": args.out_dir / "q050_asof_gate_reference_diff.csv",
        "summary_json": args.out_dir / "q050_asof_gate_freeze_summary.json",
        "report": args.out_dir / "q050_asof_gate_freeze_report.md",
    }
    frozen.to_csv(outputs["frozen_orders_csv"], index=False)
    decisions.drop(columns=["stable_key"]).to_csv(outputs["gate_decisions_csv"], index=False)
    threshold_rows(decisions).to_csv(outputs["thresholds_csv"], index=False)
    diff = compare_orders(frozen, reference.drop(columns=["stable_key"]))
    diff_columns = ["stable_key", "diff_type", "columns"]
    pd.DataFrame(diff["diff_rows"], columns=diff_columns).to_csv(outputs["diff_csv"], index=False)

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "strategy": "q0.45 source order stream + action_score train-window q0.50 as-of gate",
        "inputs": {
            "source_orders": str(args.source_orders),
            "reference_q050": str(args.reference_q050),
        },
        "parameters": {
            "quantile": float(args.quantile),
            "min_train_orders": int(args.min_train_orders),
        },
        "counts": {
            "source_orders": int(len(source)),
            "frozen_orders": int(len(frozen)),
            "reference_orders": int(len(reference)),
            "dropped_orders": int(len(source) - len(frozen)),
            "unique_sessions_source": int(source["session_date"].nunique()),
            "unique_sessions_frozen": int(frozen["session_date"].nunique()),
        },
        "threshold_audit": threshold_audit(decisions),
        "reference_reproduction": {
            "row_count_match": bool(len(frozen) == len(reference)),
            "stable_key_match": bool(
                set(stable_keys(frozen)) == set(stable_keys(reference.drop(columns=["stable_key"])))
            ),
            "all_common_columns_equal": bool(diff["all_common_columns_equal"]),
            "diff_row_count": int(len(diff["diff_rows"])),
        },
        "no_lookahead_audit": {
            "gate_thresholds_from_source_order_train_windows_only": True,
            "each_threshold_train_end_before_or_at_session_date": bool(decisions["train_end_before_session"].all()),
            "action_score_gate_drops_only": True,
            "no_daily_best_score": True,
            "no_daily_quota": True,
            "does_not_generate_q045_source_orders": True,
        },
        "readiness": {
            "q050_gate_frozen": True,
            "historical_q050_orders_reproduced": bool(
                len(frozen) == len(reference)
                and set(stable_keys(frozen)) == set(stable_keys(reference.drop(columns=["stable_key"])))
                and diff["all_common_columns_equal"]
            ),
            "q045_source_order_generator_frozen": False,
            "online_signal_generation_fully_frozen": False,
            "live_trading_ready": False,
        },
        "remaining_gaps": [
            "This freezes only the q0.50 gate over an existing q0.45 source order stream.",
            "The upstream q0.45 source order/model generator still needs a deployable as-of artifact.",
            "Live paper tickets must be generated from fresh as-of features, not from this historical source-order CSV.",
        ],
        "outputs": {key: str(value) for key, value in outputs.items()},
    }
    outputs["summary_json"].write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    outputs["report"].write_text(write_report(summary), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"session_date", "signal_time", "signal_index", "limit_price", "action_score", "wf_train_start", "wf_train_end"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"{path} missing required columns: {missing}")
    frame["session_date"] = frame["session_date"].astype(str)
    frame["signal_index"] = pd.to_numeric(frame["signal_index"], errors="raise").astype(int)
    frame["limit_price"] = pd.to_numeric(frame["limit_price"], errors="raise")
    frame = frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True).copy()
    frame["stable_key"] = stable_keys(frame)
    if int(frame.groupby("session_date").size().max()) > 1:
        raise RuntimeError("Expected at most one source order per session.")
    return frame


def stable_keys(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["session_date"].astype(str)
        + "|"
        + frame["signal_time"].astype(str)
        + "|"
        + frame["signal_index"].astype(str)
        + "|"
        + frame["limit_price"].map(lambda value: f"{float(value):.6f}")
    )


def build_gate_decisions(source: pd.DataFrame, *, quantile: float, min_train_orders: int) -> pd.DataFrame:
    threshold_cache: dict[tuple[str, str], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for order in source.to_dict("records"):
        train_start = str(order["wf_train_start"])
        train_end = str(order["wf_train_end"])
        threshold = threshold_for_window(source, train_start, train_end, quantile, min_train_orders, threshold_cache)
        action_score = finite_float(order["action_score"])
        gate_pass = bool(threshold["fallback_pass_all"] or (action_score is not None and action_score >= threshold["threshold"]))
        rows.append(
            {
                "stable_key": str(order["stable_key"]),
                "session_date": str(order["session_date"]),
                "signal_time": str(order["signal_time"]),
                "signal_index": int(order["signal_index"]),
                "limit_price": float(order["limit_price"]),
                "action_score": action_score,
                "gate_quantile": float(quantile),
                "gate_threshold": threshold["threshold"],
                "gate_pass": gate_pass,
                "threshold_source": "selected_order_wf_train_window",
                "train_start": train_start,
                "train_end": train_end,
                "train_order_count": int(threshold["train_order_count"]),
                "min_train_orders": int(min_train_orders),
                "fallback_pass_all": bool(threshold["fallback_pass_all"]),
                "train_end_before_session": str(train_end) <= str(order["session_date"]),
                "wf_fold": order.get("wf_fold", ""),
                "wf_test_start": order.get("wf_test_start", ""),
                "wf_test_end": order.get("wf_test_end", ""),
            }
        )
    return pd.DataFrame(rows)


def threshold_for_window(
    source: pd.DataFrame,
    train_start: str,
    train_end: str,
    quantile: float,
    min_train_orders: int,
    cache: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    key = (train_start, train_end)
    if key in cache:
        return cache[key]
    values = pd.to_numeric(
        source.loc[source["session_date"].between(train_start, train_end), "action_score"],
        errors="coerce",
    ).replace([math.inf, -math.inf], math.nan)
    values = values.dropna()
    if len(values) < min_train_orders:
        out = {"threshold": math.nan, "train_order_count": int(len(values)), "fallback_pass_all": True}
    else:
        out = {
            "threshold": float(values.quantile(quantile)),
            "train_order_count": int(len(values)),
            "fallback_pass_all": False,
        }
    cache[key] = out
    return out


def threshold_rows(decisions: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "train_start",
        "train_end",
        "gate_quantile",
        "gate_threshold",
        "train_order_count",
        "min_train_orders",
        "fallback_pass_all",
    ]
    return decisions[columns].drop_duplicates().sort_values(["train_start", "train_end"]).reset_index(drop=True)


def threshold_audit(decisions: pd.DataFrame) -> dict[str, Any]:
    thresholds = threshold_rows(decisions)
    return {
        "threshold_windows": int(len(thresholds)),
        "fallback_pass_all_windows": int(thresholds["fallback_pass_all"].sum()),
        "min_train_order_count": int(thresholds["train_order_count"].min()) if len(thresholds) else 0,
        "max_train_order_count": int(thresholds["train_order_count"].max()) if len(thresholds) else 0,
        "dropped_orders": int((~decisions["gate_pass"]).sum()),
        "passed_orders": int(decisions["gate_pass"].sum()),
    }


def compare_orders(frozen: pd.DataFrame, reference: pd.DataFrame) -> dict[str, Any]:
    common_cols = [col for col in reference.columns if col in frozen.columns]
    frozen_by_key = frozen.assign(stable_key=stable_keys(frozen)).set_index("stable_key", drop=False)
    reference_by_key = reference.assign(stable_key=stable_keys(reference)).set_index("stable_key", drop=False)
    all_keys = sorted(set(frozen_by_key.index) | set(reference_by_key.index))
    diff_rows: list[dict[str, Any]] = []
    for key in all_keys:
        row: dict[str, Any] = {"stable_key": key}
        if key not in frozen_by_key.index:
            diff_rows.append({**row, "diff_type": "missing_from_frozen"})
            continue
        if key not in reference_by_key.index:
            diff_rows.append({**row, "diff_type": "extra_in_frozen"})
            continue
        changes = []
        for col in common_cols:
            left = frozen_by_key.loc[key, col]
            right = reference_by_key.loc[key, col]
            if not values_equal(left, right):
                changes.append(col)
        if changes:
            diff_rows.append({**row, "diff_type": "column_mismatch", "columns": ",".join(changes[:20])})
    return {
        "all_common_columns_equal": len(diff_rows) == 0,
        "diff_rows": diff_rows,
    }


def values_equal(left: Any, right: Any) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    if isinstance(left, (int, float)) or isinstance(right, (int, float)):
        try:
            return abs(float(left) - float(right)) < 1e-9
        except (TypeError, ValueError):
            return False
    return str(left) == str(right)


def finite_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def write_report(summary: dict[str, Any]) -> str:
    counts = summary["counts"]
    threshold = summary["threshold_audit"]
    reproduction = summary["reference_reproduction"]
    readiness = summary["readiness"]
    lines = [
        "# TQQQ q0.50 As-Of Gate Freeze",
        "",
        "## Scope",
        "",
        "- Freezes only the q0.50 action-score gate over the existing q0.45 source order stream.",
        "- Gate thresholds are computed from each order's selected-order walk-forward train window.",
        "- The script drops or keeps already-selected q0.45 orders; it does not generate q0.45 source orders.",
        "- No retraining, no reselection, no threshold scan.",
        "",
        "## Counts",
        "",
        f"- source orders: {counts['source_orders']}",
        f"- frozen q0.50 orders: {counts['frozen_orders']}",
        f"- reference q0.50 orders: {counts['reference_orders']}",
        f"- dropped orders: {counts['dropped_orders']}",
        "",
        "## Threshold Audit",
        "",
        f"- threshold windows: {threshold['threshold_windows']}",
        f"- fallback pass-all windows: {threshold['fallback_pass_all_windows']}",
        f"- train order count range: {threshold['min_train_order_count']} to {threshold['max_train_order_count']}",
        f"- passed orders: {threshold['passed_orders']}",
        f"- dropped orders: {threshold['dropped_orders']}",
        "",
        "## Reference Reproduction",
        "",
        f"- row count match: `{reproduction['row_count_match']}`",
        f"- stable key match: `{reproduction['stable_key_match']}`",
        f"- all common columns equal: `{reproduction['all_common_columns_equal']}`",
        f"- diff row count: `{reproduction['diff_row_count']}`",
        "",
        "## Readiness",
        "",
    ]
    for key, value in readiness.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Remaining Gaps", ""])
    for gap in summary["remaining_gaps"]:
        lines.append(f"- {gap}")
    lines.extend(["", "## Outputs", ""])
    for label, path in summary["outputs"].items():
        lines.append(f"- {label}: `{path}`")
    return "\n".join(lines) + "\n"


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
