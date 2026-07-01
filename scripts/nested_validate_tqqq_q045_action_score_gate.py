from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_q045_extended_context_inputs_20260628_v1"
    / "q045_top_orders_with_extended_context.csv"
)
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_goal_probe_20260629_v1"
    / "tqqq_action_policy_goal_trades.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_action_score_nested_gate_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Nested validation for q0.45 selected-order action-score gates. "
            "Fixed q gates use selected-order train-window thresholds only. "
            "The nested selector chooses among predeclared q gates using only each fold's train-period trades."
        )
    )
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--fixed-export-quantiles", default="0.35,0.50")
    parser.add_argument("--min-threshold-train-orders", type=int, default=30)
    parser.add_argument("--min-selection-train-trades", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--validation-start", default="2025-10-27")
    parser.add_argument("--recent-start", default="2026-05-27")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orders = load_orders(args.orders)
    trades = load_trades(args.trades)
    quantiles = parse_float_csv(args.quantiles)
    fixed_exports = parse_float_csv(args.fixed_export_quantiles)

    candidates = build_candidates(quantiles)
    pass_sessions_by_candidate = build_pass_sessions(
        orders=orders,
        candidates=candidates,
        min_train_orders=int(args.min_threshold_train_orders),
    )
    folds = build_folds(orders)

    fixed_order_files: dict[str, str] = {}
    for quantile in fixed_exports:
        candidate_id = candidate_id_for_quantile(quantile)
        filtered = orders.loc[orders["session_date"].isin(pass_sessions_by_candidate[candidate_id])].copy()
        path = args.out_dir / f"fixed_action_score_high_q{quantile:.2f}_orders.csv"
        filtered.to_csv(path, index=False)
        fixed_order_files[candidate_id] = str(path)

    fold_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    nested_session_pass: dict[str, bool] = {}
    nested_candidate_by_fold: dict[int, str] = {}

    for fold in folds:
        fold_candidates = score_fold_candidates(
            trades=trades,
            candidates=candidates,
            pass_sessions_by_candidate=pass_sessions_by_candidate,
            fold=fold,
            args=args,
        )
        candidate_rows.extend(fold_candidates)
        selected = select_fold_candidate(fold_candidates, args)
        fold_rows.append(selected)
        nested_candidate_by_fold[int(fold["wf_fold"])] = str(selected["candidate_id"])

        test_orders = orders.loc[orders["wf_fold"].astype(int) == int(fold["wf_fold"])]
        selected_pass = pass_sessions_by_candidate[str(selected["candidate_id"])]
        for session_date in test_orders["session_date"].astype(str).tolist():
            nested_session_pass[session_date] = session_date in selected_pass

    nested_orders = orders.loc[orders["session_date"].map(nested_session_pass).fillna(False).astype(bool)].copy()
    nested_path = args.out_dir / "nested_action_score_gate_orders.csv"
    nested_orders.to_csv(nested_path, index=False)

    baseline_preview = preview_row(
        label="baseline_q045",
        trades=trades,
        pass_sessions=set(orders["session_date"].astype(str)),
        args=args,
    )
    fixed_preview_rows = []
    for quantile in fixed_exports:
        candidate_id = candidate_id_for_quantile(quantile)
        fixed_preview_rows.append(
            preview_row(
                label=f"fixed_{candidate_id}",
                trades=trades,
                pass_sessions=pass_sessions_by_candidate[candidate_id],
                args=args,
            )
        )
    nested_preview = preview_row(
        label="nested_selector_preview",
        trades=trades,
        pass_sessions={session for session, passed in nested_session_pass.items() if passed},
        args=args,
    )
    preview_rows = [baseline_preview, *fixed_preview_rows, nested_preview]

    fold_path = args.out_dir / "nested_action_score_fold_selection.csv"
    candidate_path = args.out_dir / "nested_action_score_candidate_train_scores.csv"
    preview_path = args.out_dir / "nested_action_score_preview_metrics.csv"
    report_path = args.out_dir / "nested_action_score_gate_report.md"
    summary_path = args.out_dir / "nested_action_score_gate_summary.json"

    pd.DataFrame(fold_rows).to_csv(fold_path, index=False)
    pd.DataFrame(candidate_rows).to_csv(candidate_path, index=False)
    pd.DataFrame(preview_rows).to_csv(preview_path, index=False)

    summary = {
        "orders": str(args.orders),
        "trades": str(args.trades),
        "out_dir": str(args.out_dir),
        "quantiles": quantiles,
        "fixed_export_quantiles": fixed_exports,
        "validation_start": args.validation_start,
        "recent_start": args.recent_start,
        "fold_count": len(folds),
        "candidate_count": len(candidates),
        "nested_orders": int(len(nested_orders)),
        "audit": {
            "one_order_per_session": bool(int(orders.groupby("session_date").size().max()) == 1),
            "thresholds_from_selected_order_wf_train_window_only": True,
            "fold_candidate_selection_uses_fold_train_trades_only": True,
            "candidates_predeclared": True,
            "drop_only_no_entry_reselection": True,
            "daily_best_score_or_quota_used": False,
            "generated_order_files_require_goal_verifier_replay": True,
        },
        "fold_selection": fold_rows,
        "preview_rows": preview_rows,
        "outputs": {
            "nested_orders": str(nested_path),
            "fixed_order_files": fixed_order_files,
            "fold_selection": str(fold_path),
            "candidate_train_scores": str(candidate_path),
            "preview_metrics": str(preview_path),
            "report": str(report_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(write_report(summary), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, ensure_ascii=False))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    required = {"session_date", "wf_fold", "wf_train_start", "wf_train_end", "wf_test_start", "wf_test_end", "action_score"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Orders missing required columns: {missing}")
    if int(frame.groupby("session_date").size().max()) > 1:
        raise RuntimeError("Expected at most one selected order per session.")
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def load_trades(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame["net_pnl"] = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    return frame.sort_values(["session_date", "entry_index", "exit_index"]).reset_index(drop=True)


def build_candidates(quantiles: list[float]) -> list[dict[str, Any]]:
    candidates = [{"candidate_id": "baseline", "quantile": math.nan, "direction": "all"}]
    for quantile in quantiles:
        candidates.append({"candidate_id": candidate_id_for_quantile(quantile), "quantile": quantile, "direction": "high"})
    return candidates


def candidate_id_for_quantile(quantile: float) -> str:
    return f"action_score_high_q{quantile:.2f}"


def build_pass_sessions(
    *,
    orders: pd.DataFrame,
    candidates: list[dict[str, Any]],
    min_train_orders: int,
) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    threshold_cache: dict[tuple[str, str, float], float | None] = {}
    all_sessions = set(orders["session_date"].astype(str))
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        if candidate_id == "baseline":
            out[candidate_id] = set(all_sessions)
            continue
        quantile = float(candidate["quantile"])
        passed: set[str] = set()
        for row in orders[["session_date", "wf_train_start", "wf_train_end", "action_score"]].to_dict("records"):
            threshold = threshold_for_window(
                orders=orders,
                train_start=str(row["wf_train_start"]),
                train_end=str(row["wf_train_end"]),
                quantile=quantile,
                min_train_orders=min_train_orders,
                cache=threshold_cache,
            )
            if threshold is None:
                passed.add(str(row["session_date"]))
                continue
            value = finite_float(row.get("action_score"))
            if value is not None and value >= threshold:
                passed.add(str(row["session_date"]))
        out[candidate_id] = passed
    return out


def threshold_for_window(
    *,
    orders: pd.DataFrame,
    train_start: str,
    train_end: str,
    quantile: float,
    min_train_orders: int,
    cache: dict[tuple[str, str, float], float | None],
) -> float | None:
    key = (train_start, train_end, quantile)
    if key in cache:
        return cache[key]
    values = pd.to_numeric(
        orders.loc[orders["session_date"].between(train_start, train_end), "action_score"],
        errors="coerce",
    ).replace([math.inf, -math.inf], math.nan)
    values = values.dropna()
    if len(values) < min_train_orders:
        cache[key] = None
    else:
        cache[key] = float(values.quantile(quantile))
    return cache[key]


def build_folds(orders: pd.DataFrame) -> list[dict[str, Any]]:
    fold_frame = (
        orders[["wf_fold", "wf_train_start", "wf_train_end", "wf_test_start", "wf_test_end"]]
        .drop_duplicates()
        .sort_values(["wf_test_start", "wf_test_end", "wf_fold"])
        .reset_index(drop=True)
    )
    return [row for row in fold_frame.to_dict("records")]


def score_fold_candidates(
    *,
    trades: pd.DataFrame,
    candidates: list[dict[str, Any]],
    pass_sessions_by_candidate: dict[str, set[str]],
    fold: dict[str, Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    train_start = str(fold["wf_train_start"])
    train_end = str(fold["wf_train_end"])
    train_trades = trades.loc[trades["session_date"].between(train_start, train_end)]
    rows = []
    baseline_sessions = pass_sessions_by_candidate["baseline"]
    baseline_metrics = metrics(train_trades.loc[train_trades["session_date"].isin(baseline_sessions)], float(args.initial_capital))
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        kept = train_trades.loc[train_trades["session_date"].isin(pass_sessions_by_candidate[candidate_id])]
        row = {
            "wf_fold": int(fold["wf_fold"]),
            "train_start": train_start,
            "train_end": train_end,
            "test_start": str(fold["wf_test_start"]),
            "test_end": str(fold["wf_test_end"]),
            "candidate_id": candidate_id,
            "quantile": candidate.get("quantile", math.nan),
            **prefix_metrics("train", metrics(kept, float(args.initial_capital))),
        }
        row["baseline_train_trades"] = int(baseline_metrics["trades"])
        row["baseline_train_win_rate"] = float(baseline_metrics["win_rate"])
        row["baseline_train_total_net_pnl"] = float(baseline_metrics["total_net_pnl"])
        row["delta_train_total_net_pnl"] = float(row["train_total_net_pnl"]) - float(baseline_metrics["total_net_pnl"])
        row["delta_train_win_rate"] = float(row["train_win_rate"]) - float(baseline_metrics["win_rate"])
        row["eligible"] = bool(
            int(row["train_trades"]) >= int(args.min_selection_train_trades)
            and float(row["train_win_rate"]) >= float(args.target_win_rate)
            and float(row["train_total_net_pnl"]) > 0.0
            and (
                candidate_id == "baseline"
                or float(row["train_total_net_pnl"]) >= float(baseline_metrics["total_net_pnl"])
                or float(row["train_win_rate"]) > float(baseline_metrics["win_rate"]) + 0.05
            )
        )
        rows.append(row)
    return rows


def select_fold_candidate(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    eligible = [row for row in rows if bool(row["eligible"])]
    if not eligible:
        baseline = next(row for row in rows if row["candidate_id"] == "baseline")
        return {**baseline, "selected": True, "selection_reason": "fallback_baseline_no_eligible_candidate"}
    eligible.sort(
        key=lambda row: (
            float(row["train_total_net_pnl"]),
            float(row["train_win_rate"]),
            int(row["train_trades"]),
            -float(row["quantile"]) if math.isfinite(float(row["quantile"])) else 0.0,
        ),
        reverse=True,
    )
    selected = eligible[0]
    return {**selected, "selected": True, "selection_reason": "best_eligible_by_train_net"}


def preview_row(
    *,
    label: str,
    trades: pd.DataFrame,
    pass_sessions: set[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    kept = trades.loc[trades["session_date"].isin(pass_sessions)].copy()
    validation = kept.loc[kept["session_date"] >= str(args.validation_start)]
    recent = kept.loc[kept["session_date"] >= str(args.recent_start)]
    return {
        "label": label,
        **prefix_metrics("validation", metrics(validation, float(args.initial_capital))),
        **prefix_metrics("recent", metrics(recent, float(args.initial_capital))),
    }


def metrics(frame: pd.DataFrame, initial_capital: float) -> dict[str, Any]:
    if frame.empty:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "total_net_pnl": 0.0,
            "worst_day": 0.0,
            "max_drawdown": 0.0,
        }
    pnl = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    equity = initial_capital
    peak = equity
    max_dd = 0.0
    for value in pnl.tolist():
        equity += float(value)
        peak = max(peak, equity)
        max_dd = min(max_dd, equity - peak)
    daily = pnl.groupby(frame["session_date"]).sum()
    return {
        "trades": int(len(frame)),
        "win_rate": float((pnl > 0.0).mean()),
        "total_net_pnl": float(pnl.sum()),
        "worst_day": float(min(0.0, daily.min())),
        "max_drawdown": float(max_dd),
    }


def prefix_metrics(prefix: str, row: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in row.items()}


def write_report(summary: dict[str, Any]) -> str:
    lines = [
        "# TQQQ q0.45 Action-Score Gate Nested Validation",
        "",
        "## Summary",
        "",
        f"- orders: `{summary['orders']}`",
        f"- trades: `{summary['trades']}`",
        f"- quantiles: `{summary['quantiles']}`",
        f"- folds: `{summary['fold_count']}`",
        f"- nested orders: `{summary['nested_orders']}`",
        "",
        "## Preview Metrics",
        "",
        "| label | validation trades | validation win | validation net | validation DD | recent net |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["preview_rows"]:
        lines.append(
            f"| `{row['label']}` | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Fold Selection",
            "",
            "| fold | test window | selected candidate | train trades | train win | train net | baseline train net | reason |",
            "|---:|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["fold_selection"]:
        lines.append(
            f"| {row['wf_fold']} | {row['test_start']} to {row['test_end']} | `{row['candidate_id']}` | "
            f"{row['train_trades']} | {row['train_win_rate']:.1%} | ${row['train_total_net_pnl']:,.2f} | "
            f"${row['baseline_train_total_net_pnl']:,.2f} | `{row['selection_reason']}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Fixed gate thresholds are computed from selected-order action_score values in each order's walk-forward train window.",
            "- Nested candidate selection uses only fold train-period trades and a predeclared action-score quantile grid.",
            "- The output only drops already-selected q0.45 sessions; it does not retrain, re-rank, apply daily quota, or reveal another same-session entry.",
            "- Preview metrics use existing filled q0.45 trade rows; generated order files must be replayed by the goal verifier for final accounting.",
            "",
            "## Files",
            "",
            f"- nested orders: `{summary['outputs']['nested_orders']}`",
            f"- fold selection: `{summary['outputs']['fold_selection']}`",
            f"- candidate train scores: `{summary['outputs']['candidate_train_scores']}`",
            f"- preview metrics: `{summary['outputs']['preview_metrics']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    for label, path in summary["outputs"]["fixed_order_files"].items():
        lines.append(f"- fixed {label} orders: `{path}`")
    return "\n".join(lines) + "\n"


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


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
