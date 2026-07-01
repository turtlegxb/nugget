from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_scalps import write_rows  # noqa: E402
from train_tqqq_leak_safe_v2 import (  # noqa: E402
    backtest_selected,
    flatten_metrics,
    hard_pass,
    no_leak_frame_check,
    research_pass,
    selection_no_leak_check,
    summarize,
    summarize_subset,
    summary_sort_key,
    threshold_column,
    validation_split_date,
)


DEFAULT_DATASET = ROOT_DIR / "data/research/sqqq_leak_safe_v3_barclose_t025_s035_h30/tqqq_leak_safe_dataset_v2.csv"
DEFAULT_MANIFEST = ROOT_DIR / "data/research/sqqq_leak_safe_v3_barclose_t025_s035_h30/feature_manifest_v2.csv"
DEFAULT_AUDIT = ROOT_DIR / "data/research/sqqq_leak_safe_v3_barclose_t025_s035_h30/leak_audit_v2.json"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/sqqq_leak_safe_v3_regime_round1"

DEFAULT_REGIME_FEATURES = (
    "gap_pct",
    "opening_move_30_pct",
    "opening_range_30_pct",
    "session_move_pct",
    "range_pos_30",
    "distance_from_running_high_pct",
    "distance_from_running_low_pct",
    "vwap_distance_pct",
    "qqq_session_move_pct",
    "uvxy_session_move_pct",
    "x_risk_on_session",
    "x_tqqq_minus_3qqq_session",
)


@dataclass(frozen=True)
class Gate:
    name: str
    feature: str
    op: str
    threshold: float
    quantile: float


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Learn causal walk-forward regime gates on leak-safe TQQQ/SQQQ datasets."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--side", default="long")
    parser.add_argument("--features", default=",".join(DEFAULT_REGIME_FEATURES))
    parser.add_argument("--gate-quantiles", default="0.10,0.20,0.30,0.40,0.60,0.70,0.80,0.90")
    parser.add_argument("--modes", default="first_gate_per_day,fixed_1030_decide,fixed_1130_decide,fixed_1330_decide")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--min-train-trades", type=int, default=35)
    parser.add_argument("--min-train-orders", type=int, default=35)
    parser.add_argument("--min-train-win-rate", type=float, default=0.55)
    parser.add_argument("--max-backtest-candidates-per-fold", type=int, default=80)
    parser.add_argument("--require-train-positive", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--exit-adverse-per-share", type=float, default=0.03)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.dataset)
    frame = frame[frame["side"].astype(str).eq(args.side)].copy().reset_index(drop=True)
    if frame.empty:
        raise RuntimeError(f"No rows for side={args.side}")
    manifest = pd.read_csv(args.manifest)
    manifest_features = {str(row.feature) for row in manifest.itertuples(index=False) if bool(row.model_use)}
    feature_columns = [
        feature.strip()
        for feature in args.features.split(",")
        if feature.strip() and feature.strip() in frame.columns and feature.strip() in manifest_features
    ]
    if not feature_columns:
        raise RuntimeError("No usable regime features found")
    dates = sorted(str(value) for value in frame["session_date"].unique())
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    frame["date_ord"] = frame["session_date"].map(date_ord).astype(int)
    split_date = validation_split_date(dates)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)

    dataset_audit = json.loads(args.dataset_audit.read_text(encoding="utf-8")) if args.dataset_audit.exists() else {}
    leak_precheck = no_leak_frame_check(frame)
    if not leak_precheck["overall_pass"]:
        raise RuntimeError(f"Dataset no-leak precheck failed: {leak_precheck}")
    if not bool(dataset_audit.get("no_leak_checks", {}).get("overall_pass", False)):
        raise RuntimeError(f"Dataset audit did not pass: {args.dataset_audit}")

    gate_quantiles = parse_float_csv(args.gate_quantiles)
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    selected, fold_rows, candidate_rows = walk_forward_regime(frame, feature_columns, gate_quantiles, modes, dates, args)
    selected_path = args.out_dir / "regime_selected_rows.csv"
    selected.to_csv(selected_path, index=False)
    write_rows(args.out_dir / "regime_fold_audit.csv", fold_rows)
    write_rows(args.out_dir / "regime_train_candidates.csv", candidate_rows)

    trades, execution_audit = backtest_selected(selected, args, mode="fold_adaptive_regime", quantile=0.0)
    trades_path = args.out_dir / "regime_trades.csv"
    write_rows(trades_path, trades)
    selection_no_leak = selection_no_leak_check(selected, "fold_adaptive_regime")
    summary_row = {
        "mode": "fold_adaptive_regime",
        "quantile": 0.0,
        "selected_rows": len(selected),
        "selected_days": int(selected["session_date"].nunique()) if len(selected) else 0,
        **selection_no_leak,
        **execution_audit,
        **flatten_metrics(summarize(trades, split_date, recent_start)),
    }
    summary_row["research_pass"] = research_pass(summary_row)
    summary_row["hard_pass"] = hard_pass(summary_row)
    write_rows(args.out_dir / "regime_summary.csv", [summary_row])

    summary = {
        "dataset": str(args.dataset),
        "manifest": str(args.manifest),
        "dataset_audit": str(args.dataset_audit),
        "out_dir": str(args.out_dir),
        "rows": len(frame),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "feature_columns": feature_columns,
        "gate_quantiles": gate_quantiles,
        "modes": modes,
        "dataset_no_leak_precheck": leak_precheck,
        "dataset_audit_overall_pass": True,
        "folds": len(fold_rows),
        "folds_with_gate": sum(1 for row in fold_rows if row.get("selected_gate")),
        "fold_no_leak_all_pass": all(bool(row["no_leak_pass"]) for row in fold_rows),
        "selected_rows_csv": str(selected_path),
        "fold_audit_csv": str(args.out_dir / "regime_fold_audit.csv"),
        "candidate_csv": str(args.out_dir / "regime_train_candidates.csv"),
        "trades_csv": str(trades_path),
        "summary_csv": str(args.out_dir / "regime_summary.csv"),
        "report": str(args.out_dir / "regime_report.md"),
        "summary_row": summary_row,
    }
    (args.out_dir / "regime_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "regime_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def walk_forward_regime(
    frame: pd.DataFrame,
    features: list[str],
    gate_quantiles: list[float],
    modes: list[str],
    dates: list[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    date_values = frame["date_ord"].to_numpy(dtype=int)
    selected_rows = []
    fold_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    fold_index = 0
    for test_start in range(args.warmup_sessions, len(dates), args.test_sessions):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_mask = (date_values >= train_start) & (date_values < test_start)
        test_mask = (date_values >= test_start) & (date_values < test_end)
        if int(train_mask.sum()) < 1000 or int(test_mask.sum()) == 0:
            continue
        fold_index += 1
        train = frame.loc[train_mask].copy()
        test = frame.loc[test_mask].copy()
        train_dates = dates[train_start:test_start]
        test_dates = dates[test_start:test_end]
        gates = build_gates(train, features, gate_quantiles)
        best_candidate: dict[str, Any] | None = None
        best_train_selected = train.head(0).copy()
        best_gate = Gate("all", "", "all", math.nan, math.nan)
        best_mode = ""
        prefilter_rows = []
        for mode in modes:
            for gate in gates:
                train_selected = select_for_gate(train, gate, mode)
                if len(train_selected) < max(1, args.min_train_orders):
                    continue
                quick = quick_metrics(train_selected)
                prefilter_rows.append(
                    {
                        "mode": mode,
                        "gate": gate,
                        "selected": train_selected,
                        **quick,
                    }
                )
        prefilter_rows.sort(key=quick_sort_key, reverse=True)
        prefilter_rows = prefilter_rows[: max(1, int(args.max_backtest_candidates_per_fold))]
        for item in prefilter_rows:
            mode = str(item["mode"])
            gate = item["gate"]
            train_selected = item["selected"]
            prepared = prepare_selected(train_selected, fold_index, gate, mode)
            trades, audit = backtest_selected(prepared, args, mode="fold_adaptive_regime", quantile=0.0)
            metrics = summarize_subset(trades)
            row = {
                "fold": fold_index,
                "mode": mode,
                "gate": gate.name,
                "feature": gate.feature,
                "op": gate.op,
                "threshold": gate.threshold,
                "threshold_quantile": gate.quantile,
                "selected_rows": len(train_selected),
                "quick_orders": int(item["orders"]),
                "quick_win_rate": float(item["quick_win_rate"]),
                "quick_mean_net_per_share": float(item["quick_mean_net_per_share"]),
                "quick_total_net_per_share": float(item["quick_total_net_per_share"]),
                **audit,
                **prefix_metrics("train", metrics),
                "candidate_pass": candidate_pass(metrics, args),
            }
            candidate_rows.append(row)
            if not row["candidate_pass"]:
                continue
            if best_candidate is None or candidate_sort_key(row) > candidate_sort_key(best_candidate):
                best_candidate = row
                best_train_selected = prepared
                best_gate = gate
                best_mode = mode
        chronological = bool(max(train_dates) < min(test_dates))
        leak_check = no_leak_frame_check(pd.concat([train, test], ignore_index=True))
        if best_candidate is None:
            fold_rows.append(
                {
                    "fold": fold_index,
                    "train_start": train_dates[0],
                    "train_end": train_dates[-1],
                    "test_start": test_dates[0],
                    "test_end": test_dates[-1],
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "selected_gate": "",
                    "selected_mode": "",
                    "threshold_source": "train_feature_quantiles_and_train_backtest_only",
                    "train_candidate_count": len(gates) * len(modes),
                    "train_backtested_candidate_count": len(prefilter_rows),
                    "test_selected_rows": 0,
                    "test_selected_days": 0,
                    "chronological_train_before_test": chronological,
                    **leak_check,
                    "no_leak_pass": chronological and leak_check["overall_pass"],
                }
            )
            continue
        test_selected = prepare_selected(select_for_gate(test, best_gate, best_mode), fold_index, best_gate, best_mode)
        selected_rows.append(test_selected)
        fold_rows.append(
            {
                "fold": fold_index,
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
                "train_rows": len(train),
                "test_rows": len(test),
                "selected_gate": best_gate.name,
                "selected_mode": best_mode,
                "threshold_source": "train_feature_quantiles_and_train_backtest_only",
                "train_candidate_count": len(gates) * len(modes),
                "train_backtested_candidate_count": len(prefilter_rows),
                "train_selected_rows": int(best_candidate["selected_rows"]),
                "train_trades": int(best_candidate["train_trades"]),
                "train_win_rate": float(best_candidate["train_win_rate"]),
                "train_total_net_pnl": float(best_candidate["train_total_net_pnl"]),
                "train_worst_day": float(best_candidate["train_worst_day"]),
                "test_selected_rows": len(test_selected),
                "test_selected_days": int(test_selected["session_date"].nunique()) if len(test_selected) else 0,
                "chronological_train_before_test": chronological,
                **leak_check,
                "no_leak_pass": chronological and leak_check["overall_pass"],
            }
        )
        _ = best_train_selected
    if selected_rows:
        selected = pd.concat(selected_rows, ignore_index=True)
        return selected.sort_values(["session_date", "decision_index"]).reset_index(drop=True), fold_rows, candidate_rows
    return frame.head(0).copy(), fold_rows, candidate_rows


def build_gates(train: pd.DataFrame, features: list[str], quantiles: list[float]) -> list[Gate]:
    gates = [Gate("all", "", "all", math.nan, math.nan)]
    for feature in features:
        values = pd.to_numeric(train[feature], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if values.nunique() < 5:
            continue
        thresholds = {quantile: float(values.quantile(quantile)) for quantile in quantiles}
        for quantile, threshold in thresholds.items():
            gates.append(Gate(f"{feature}_le_q{quantile:.2f}", feature, "<=", threshold, quantile))
            gates.append(Gate(f"{feature}_ge_q{quantile:.2f}", feature, ">=", threshold, quantile))
    return gates


def select_for_gate(frame: pd.DataFrame, gate: Gate, mode: str) -> pd.DataFrame:
    if mode.startswith("fixed_") and mode.endswith("_decide"):
        minute = fixed_mode_minute(mode)
        base = frame[frame["order_start_minute"] > minute].sort_values(["session_date", "order_start_minute", "decision_index"])
        base = base.groupby("session_date", sort=False).head(1).reset_index(drop=True)
        return apply_gate(base, gate)
    gated = apply_gate(frame, gate).sort_values(["session_date", "decision_index"])
    if mode == "first_gate_per_day":
        return gated.groupby("session_date", sort=False).head(1).reset_index(drop=True)
    raise ValueError(f"Unknown regime mode: {mode}")


def apply_gate(frame: pd.DataFrame, gate: Gate) -> pd.DataFrame:
    if gate.op == "all":
        return frame.copy()
    values = pd.to_numeric(frame[gate.feature], errors="coerce")
    if gate.op == "<=":
        return frame[values <= gate.threshold].copy()
    if gate.op == ">=":
        return frame[values >= gate.threshold].copy()
    raise ValueError(f"Unknown gate op: {gate.op}")


def prepare_selected(frame: pd.DataFrame, fold_index: int, gate: Gate, mode: str) -> pd.DataFrame:
    selected = frame.copy()
    selected["wf_fold"] = fold_index
    selected["wf_prob"] = 1.0
    selected[threshold_column(0.0)] = 0.0
    selected["regime_gate"] = gate.name
    selected["regime_feature"] = gate.feature
    selected["regime_op"] = gate.op
    selected["regime_threshold"] = gate.threshold
    selected["regime_threshold_quantile"] = gate.quantile
    selected["regime_mode"] = mode
    return selected


def candidate_pass(metrics: dict[str, Any], args: argparse.Namespace) -> bool:
    if int(metrics["trades"]) < int(args.min_train_trades):
        return False
    if float(metrics["win_rate"]) < float(args.min_train_win_rate):
        return False
    if args.require_train_positive and float(metrics["total_net_pnl"]) <= 0.0:
        return False
    return True


def quick_metrics(selected: pd.DataFrame) -> dict[str, Any]:
    net = pd.to_numeric(selected["net_per_share"], errors="coerce").fillna(0.0)
    return {
        "orders": int(len(selected)),
        "quick_win_rate": float((net > 0.0).mean()) if len(selected) else 0.0,
        "quick_mean_net_per_share": float(net.mean()) if len(selected) else 0.0,
        "quick_total_net_per_share": float(net.sum()) if len(selected) else 0.0,
    }


def quick_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    orders = max(1, int(row["orders"]))
    return (
        float(row["quick_mean_net_per_share"]) * math.sqrt(orders),
        float(row["quick_win_rate"]),
        float(row["quick_total_net_per_share"]),
        orders,
    )


def candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        float(row["train_total_net_pnl"]),
        float(row["train_profit_factor"]),
        float(row["train_win_rate"]),
        int(row["train_trades"]),
        float(row["train_worst_day"]),
    )


def fixed_mode_minute(mode: str) -> int:
    label = mode.removeprefix("fixed_").removesuffix("_decide")
    if len(label) != 4 or not label.isdigit():
        raise ValueError(f"Invalid fixed mode: {mode}")
    return int(label[:2]) * 60 + int(label[2:])


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in metrics.items():
        if key == "outcomes":
            out[f"{prefix}_{key}"] = json.dumps(value, sort_keys=True)
        else:
            out[f"{prefix}_{key}"] = value
    return out


def parse_float_csv(raw: str) -> list[float]:
    values = sorted({float(item.strip()) for item in raw.split(",") if item.strip()})
    for value in values:
        if not 0.0 < value < 1.0:
            raise ValueError(f"quantile must be between 0 and 1: {value}")
    return values


def write_report(path: Path, summary: dict[str, Any]) -> None:
    row = summary["summary_row"]
    lines = [
        "# Leak-Safe Regime Gate Round",
        "",
        "## Conclusion",
        "",
        f"- dataset no-leak precheck: `{summary['dataset_no_leak_precheck']['overall_pass']}`",
        f"- fold no-leak all pass: `{summary['fold_no_leak_all_pass']}`",
        f"- folds with selected gate: {summary['folds_with_gate']} / {summary['folds']}",
        f"- selected rows: {row['selected_rows']}; filled trades: {row['all_trades']}",
        f"- validation: {row['validation_trades']} trades, win {float(row['validation_win_rate']):.1%}, net ${float(row['validation_total_net_pnl']):,.2f}",
        f"- all: win {float(row['all_win_rate']):.1%}, net ${float(row['all_total_net_pnl']):,.2f}",
        f"- hard pass: `{row['hard_pass']}`; research pass: `{row['research_pass']}`",
        "",
        "## No-Leak Rule",
        "",
        "For each fold, gate thresholds are computed from train feature quantiles only, gate selection uses train backtest only, and test rows are selected after the gate is fixed.",
        "",
        "## Files",
        "",
        f"- summary CSV: `{summary['summary_csv']}`",
        f"- trades CSV: `{summary['trades_csv']}`",
        f"- fold audit CSV: `{summary['fold_audit_csv']}`",
        f"- candidate CSV: `{summary['candidate_csv']}`",
        f"- selected rows CSV: `{summary['selected_rows_csv']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_native(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
