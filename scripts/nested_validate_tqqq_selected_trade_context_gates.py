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
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from scan_tqqq_selected_trade_context_gates import (  # noqa: E402
    DEFAULT_FEATURES,
    DEFAULT_HISTORY,
    DEFAULT_ORDERS,
    DEFAULT_TRADE_FILES,
    adjust_trades,
    apply_gate,
    available_features,
    finite_float,
    load_history,
    load_orders,
    load_trades,
    metrics,
    parse_float_csv,
    parse_str_csv,
    parse_trade_files,
    to_native,
)


DEFAULT_OUT_DIR = (
    ROOT_DIR / "data/research/tqqq_fast_resolution_action_policy_q045_nested_extended_context_gate_20260628_v1"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Nested walk-forward validation for q0.45 selected-trade extended-context overlays. "
            "For every test fold, the gate family is selected using only that fold's train window, "
            "then applied to the fold's selected orders."
        )
    )
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--trade-file", action="append", default=None, help="label:/path/to/trades.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--directions", default="high,low")
    parser.add_argument("--fail-actions", default="drop,scale_0p25,scale_0p5")
    parser.add_argument("--validation-start", default="2025-10-27")
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument("--min-train-feature-sessions", type=int, default=80)
    parser.add_argument("--min-selection-train-trades", type=int, default=20)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--top-candidates-per-fold", type=int, default=8)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orders = load_orders(args.orders)
    history = load_history(args.history_features)
    features = available_features(parse_str_csv(args.features), orders, history)
    quantiles = parse_float_csv(args.quantiles)
    directions = parse_str_csv(args.directions)
    fail_actions = parse_str_csv(args.fail_actions)
    trade_files = parse_trade_files(args.trade_file)
    trades_by_label = {label: load_trades(path) for label, path in trade_files}
    all_trade_dates = [str(row) for trades in trades_by_label.values() for row in trades["session_date"].tolist()]
    recent_start = (date.fromisoformat(max(all_trade_dates)) - timedelta(days=int(args.recent_days))).isoformat()

    audit = {
        "orders": str(args.orders),
        "history_features": str(args.history_features),
        "one_order_per_session": int(orders.groupby("session_date").size().max()) == 1,
        "thresholds_from_wf_train_window_only": True,
        "gate_family_selected_inside_each_fold": True,
        "fold_selection_uses_train_period_only": True,
        "drop_or_scale_only_no_entry_reselection": True,
        "chronological_train_before_session_all_pass": bool(
            (orders["wf_train_end"].astype(str) < orders["session_date"].astype(str)).all()
        ),
    }
    if not audit["one_order_per_session"]:
        raise RuntimeError("Nested selected-trade validation requires at most one selected order per session.")

    folds = build_folds(orders)
    candidates = build_candidates(features, directions, quantiles, fail_actions)
    gated_cache = build_gated_cache(
        orders=orders,
        history=history,
        candidates=candidates,
        min_train_sessions=int(args.min_train_feature_sessions),
    )

    fold_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    order_scale: dict[str, float] = {}
    order_meta: dict[str, dict[str, Any]] = {}

    for fold in folds:
        fold_candidates = score_fold_candidates(
            fold=fold,
            candidates=candidates,
            gated_cache=gated_cache,
            trades_by_label=trades_by_label,
            args=args,
        )
        candidate_rows.extend(fold_candidates[: int(args.top_candidates_per_fold)])
        selected = select_fold_candidate(fold_candidates, args)
        fold_rows.append(selected)
        apply_selected_to_fold(
            orders=orders,
            fold=fold,
            selected=selected,
            gated_cache=gated_cache,
            order_scale=order_scale,
            order_meta=order_meta,
        )

    nested_orders = build_nested_orders(orders, order_scale, order_meta)
    baseline_rows = scenario_summary_rows(
        trades_by_label=trades_by_label,
        scale_by_session=None,
        label="baseline",
        validation_start=args.validation_start,
        recent_start=recent_start,
        args=args,
    )
    nested_preview_rows = scenario_summary_rows(
        trades_by_label=trades_by_label,
        scale_by_session=order_scale,
        label="nested_preview",
        validation_start=args.validation_start,
        recent_start=recent_start,
        args=args,
        baseline_by_scenario={row["scenario_label"]: row for row in baseline_rows},
    )

    orders_path = args.out_dir / "q045_nested_extended_context_orders.csv"
    fold_path = args.out_dir / "nested_context_gate_fold_selection.csv"
    candidate_path = args.out_dir / "nested_context_gate_candidate_rows.csv"
    baseline_path = args.out_dir / "nested_context_gate_baseline_scenarios.csv"
    preview_path = args.out_dir / "nested_context_gate_preview_scenarios.csv"
    report_path = args.out_dir / "nested_context_gate_report.md"
    summary_path = args.out_dir / "nested_context_gate_summary.json"

    nested_orders.to_csv(orders_path, index=False)
    pd.DataFrame(fold_rows).to_csv(fold_path, index=False)
    pd.DataFrame(candidate_rows).to_csv(candidate_path, index=False)
    pd.DataFrame(baseline_rows).to_csv(baseline_path, index=False)
    pd.DataFrame(nested_preview_rows).to_csv(preview_path, index=False)

    summary = {
        "out_dir": str(args.out_dir),
        "features": features,
        "trade_files": [{"label": label, "path": str(path)} for label, path in trade_files],
        "validation_start": args.validation_start,
        "recent_start": recent_start,
        "candidate_count": len(candidates),
        "fold_count": len(folds),
        "audit": audit,
        "fold_selection_rows": fold_rows,
        "baseline_rows": baseline_rows,
        "nested_preview_rows": nested_preview_rows,
        "outputs": {
            "nested_orders": str(orders_path),
            "fold_selection": str(fold_path),
            "candidate_rows": str(candidate_path),
            "baseline_scenarios": str(baseline_path),
            "nested_preview_scenarios": str(preview_path),
            "report": str(report_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_folds(orders: pd.DataFrame) -> list[dict[str, Any]]:
    required = {"wf_fold", "wf_train_start", "wf_train_end", "wf_test_start", "wf_test_end"}
    missing = sorted(required - set(orders.columns))
    if missing:
        raise RuntimeError(f"Orders missing fold columns: {missing}")
    fold_frame = (
        orders[["wf_fold", "wf_train_start", "wf_train_end", "wf_test_start", "wf_test_end"]]
        .drop_duplicates()
        .sort_values(["wf_test_start", "wf_test_end", "wf_fold"])
        .reset_index(drop=True)
    )
    return [row for row in fold_frame.to_dict("records")]


def build_candidates(
    features: list[str],
    directions: list[str],
    quantiles: list[float],
    fail_actions: list[str],
) -> list[dict[str, Any]]:
    candidates = [{"candidate_id": "baseline", "feature": "none", "direction": "all", "quantile": math.nan, "fail_action": "none"}]
    for feature in features:
        for direction in directions:
            if direction not in {"high", "low"}:
                raise ValueError(f"Unsupported direction: {direction}")
            for quantile in quantiles:
                for fail_action in fail_actions:
                    candidates.append(
                        {
                            "candidate_id": f"{feature}|{direction}|q{quantile:.2f}|{fail_action}",
                            "feature": feature,
                            "direction": direction,
                            "quantile": quantile,
                            "fail_action": fail_action,
                        }
                    )
    return candidates


def build_gated_cache(
    *,
    orders: pd.DataFrame,
    history: pd.DataFrame,
    candidates: list[dict[str, Any]],
    min_train_sessions: int,
) -> dict[str, pd.DataFrame]:
    cache: dict[str, pd.DataFrame] = {}
    threshold_cache: dict[tuple[str, str, str, float], float | None] = {}
    for candidate in candidates:
        if candidate["candidate_id"] == "baseline":
            base = orders[["session_date", "signal_index", "wf_fold"]].copy()
            base["gate_pass"] = True
            base["gate_threshold"] = math.nan
        else:
            base = apply_gate(
                orders,
                history,
                str(candidate["feature"]),
                str(candidate["direction"]),
                float(candidate["quantile"]),
                min_train_sessions,
                threshold_cache,
            )
            base = orders[["session_date", "signal_index", "wf_fold"]].merge(
                base[["session_date", "gate_pass", "gate_threshold"]],
                on="session_date",
                how="left",
            )
            base["gate_pass"] = base["gate_pass"].fillna(False).astype(bool)
        cache[str(candidate["candidate_id"])] = base
    return cache


def score_fold_candidates(
    *,
    fold: dict[str, Any],
    candidates: list[dict[str, Any]],
    gated_cache: dict[str, pd.DataFrame],
    trades_by_label: dict[str, pd.DataFrame],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows = []
    train_start = str(fold["wf_train_start"])
    train_end = str(fold["wf_train_end"])
    base_by_scenario = {}
    for scenario_label, trades in trades_by_label.items():
        train_trades = trades[trades["session_date"].between(train_start, train_end)].copy()
        base_by_scenario[scenario_label] = metrics(train_trades, float(args.initial_capital))

    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        pass_by_session = dict(zip(gated_cache[candidate_id]["session_date"], gated_cache[candidate_id]["gate_pass"], strict=True))
        scenario_rows = []
        for scenario_label, trades in trades_by_label.items():
            train_trades = trades[trades["session_date"].between(train_start, train_end)].copy()
            if candidate_id == "baseline":
                adjusted = train_trades
            else:
                adjusted = adjust_trades(train_trades, pass_by_session, str(candidate["fail_action"]))
            row = metrics(adjusted, float(args.initial_capital))
            base = base_by_scenario[scenario_label]
            row["scenario_label"] = scenario_label
            row["delta_total_net_pnl"] = float(row["total_net_pnl"]) - float(base["total_net_pnl"])
            row["delta_trades"] = int(row["trades"]) - int(base["trades"])
            scenario_rows.append(row)
        pass_orders, fail_orders = fold_gate_counts(gated_cache[candidate_id], train_start, train_end)
        row = summarize_candidate_for_fold(fold, candidate, scenario_rows, pass_orders, fail_orders, args)
        rows.append(row)
    rows.sort(key=fold_candidate_sort_key, reverse=True)
    return rows


def fold_gate_counts(gated: pd.DataFrame, start_date: str, end_date: str) -> tuple[int, int]:
    frame = gated[gated["session_date"].between(start_date, end_date)]
    if frame.empty:
        return 0, 0
    passed = int(frame["gate_pass"].sum())
    return passed, int(len(frame) - passed)


def summarize_candidate_for_fold(
    fold: dict[str, Any],
    candidate: dict[str, Any],
    scenario_rows: list[dict[str, Any]],
    pass_orders: int,
    fail_orders: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    deltas = [float(row["delta_total_net_pnl"]) for row in scenario_rows]
    trades = [int(row["trades"]) for row in scenario_rows]
    win_rates = [float(row["win_rate"]) for row in scenario_rows]
    totals = [float(row["total_net_pnl"]) for row in scenario_rows]
    worst_days = [float(row["worst_day"]) for row in scenario_rows]
    positive_delta_scenarios = sum(delta >= 0.0 for delta in deltas)
    min_train_trades = min(trades) if trades else 0
    candidate_id = str(candidate["candidate_id"])
    eligible = (
        candidate_id == "baseline"
        or (
            min_train_trades >= int(args.min_selection_train_trades)
            and positive_delta_scenarios == len(scenario_rows)
            and min(deltas) > 0.0
            and min(worst_days) >= -float(args.daily_loss_limit) - 1e-6
        )
    )
    return {
        "wf_fold": fold["wf_fold"],
        "wf_train_start": str(fold["wf_train_start"]),
        "wf_train_end": str(fold["wf_train_end"]),
        "wf_test_start": str(fold["wf_test_start"]),
        "wf_test_end": str(fold["wf_test_end"]),
        "candidate_id": candidate_id,
        "feature": candidate["feature"],
        "direction": candidate["direction"],
        "quantile": candidate["quantile"],
        "fail_action": candidate["fail_action"],
        "train_pass_orders": pass_orders,
        "train_fail_orders": fail_orders,
        "train_scenarios": len(scenario_rows),
        "train_positive_delta_scenarios": positive_delta_scenarios,
        "train_min_trades": min_train_trades,
        "train_min_win_rate": min(win_rates) if win_rates else 0.0,
        "train_min_total_net_pnl": min(totals) if totals else 0.0,
        "train_sum_total_net_pnl": sum(totals),
        "train_min_delta_net": min(deltas) if deltas else 0.0,
        "train_sum_delta_net": sum(deltas),
        "train_min_worst_day": min(worst_days) if worst_days else 0.0,
        "eligible_for_selection": bool(eligible),
        "selected": False,
    }


def select_fold_candidate(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    eligible = [row for row in rows if bool(row["eligible_for_selection"])]
    if not eligible:
        selected = next(row for row in rows if row["candidate_id"] == "baseline").copy()
    else:
        selected = sorted(eligible, key=fold_candidate_sort_key, reverse=True)[0].copy()
    if selected["candidate_id"] != "baseline" and float(selected["train_min_delta_net"]) <= 0.0:
        selected = next(row for row in rows if row["candidate_id"] == "baseline").copy()
    selected["selected"] = True
    return selected


def apply_selected_to_fold(
    *,
    orders: pd.DataFrame,
    fold: dict[str, Any],
    selected: dict[str, Any],
    gated_cache: dict[str, pd.DataFrame],
    order_scale: dict[str, float],
    order_meta: dict[str, dict[str, Any]],
) -> None:
    test_start = str(fold["wf_test_start"])
    test_end = str(fold["wf_test_end"])
    test_orders = orders[orders["session_date"].between(test_start, test_end)]
    candidate_id = str(selected["candidate_id"])
    gated = gated_cache[candidate_id]
    gate_by_session = dict(zip(gated["session_date"], gated["gate_pass"], strict=True))
    threshold_by_session = dict(zip(gated["session_date"], gated["gate_threshold"], strict=True))
    for row in test_orders.to_dict("records"):
        session_date = str(row["session_date"])
        scale = 1.0
        gate_pass = True
        if candidate_id != "baseline":
            gate_pass = bool(gate_by_session.get(session_date, False))
            if not gate_pass:
                scale = scale_for_fail_action(str(selected["fail_action"]))
        order_scale[session_date] = scale
        order_meta[session_date] = {
            "nested_context_candidate_id": candidate_id,
            "nested_context_feature": selected["feature"],
            "nested_context_direction": selected["direction"],
            "nested_context_quantile": selected["quantile"],
            "nested_context_fail_action": selected["fail_action"],
            "nested_context_gate_pass": gate_pass,
            "nested_context_gate_threshold": threshold_by_session.get(session_date, math.nan),
            "nested_context_scale": scale,
            "nested_context_selection_train_min_delta_net": selected["train_min_delta_net"],
            "nested_context_selection_train_sum_delta_net": selected["train_sum_delta_net"],
        }


def scale_for_fail_action(fail_action: str) -> float:
    if fail_action == "drop":
        return 0.0
    if fail_action.startswith("scale_"):
        return float(fail_action.removeprefix("scale_").replace("p", "."))
    if fail_action == "none":
        return 1.0
    raise ValueError(f"Unsupported fail action: {fail_action}")


def build_nested_orders(
    orders: pd.DataFrame,
    order_scale: dict[str, float],
    order_meta: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    out = orders.copy()
    out["wf_base_position_scale"] = pd.to_numeric(out.get("wf_position_scale", out.get("position_scale", 1.0)), errors="coerce")
    out["wf_base_position_scale"] = out["wf_base_position_scale"].fillna(1.0)
    out["nested_context_scale"] = out["session_date"].astype(str).map(order_scale).fillna(1.0).astype(float)
    out["wf_position_scale"] = (out["wf_base_position_scale"] * out["nested_context_scale"]).clip(lower=0.0)
    meta_frame = pd.DataFrame(
        [{"session_date": session_date, **meta} for session_date, meta in order_meta.items()]
    )
    if not meta_frame.empty:
        out = out.merge(meta_frame, on="session_date", how="left", suffixes=("", "_meta"))
    for column, default in {
        "nested_context_candidate_id": "baseline",
        "nested_context_feature": "none",
        "nested_context_direction": "all",
        "nested_context_fail_action": "none",
        "nested_context_gate_pass": True,
    }.items():
        if column not in out.columns:
            out[column] = default
        else:
            out[column] = out[column].fillna(default)
    return out


def scenario_summary_rows(
    *,
    trades_by_label: dict[str, pd.DataFrame],
    scale_by_session: dict[str, float] | None,
    label: str,
    validation_start: str,
    recent_start: str,
    args: argparse.Namespace,
    baseline_by_scenario: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    out = []
    for scenario_label, trades in trades_by_label.items():
        adjusted = apply_scale_preview(trades, scale_by_session) if scale_by_session is not None else trades.copy()
        row = {
            "preview_label": label,
            "scenario_label": scenario_label,
            **prefix_metrics("", metrics(adjusted, float(args.initial_capital))),
            **prefix_metrics(
                "validation",
                metrics(adjusted[adjusted["session_date"] >= validation_start], float(args.initial_capital)),
            ),
            **prefix_metrics(
                "recent",
                metrics(adjusted[adjusted["session_date"] >= recent_start], float(args.initial_capital)),
            ),
        }
        row.update(pass_flags(row, args))
        if baseline_by_scenario and scenario_label in baseline_by_scenario:
            base = baseline_by_scenario[scenario_label]
            row["delta_validation_trades"] = int(row["validation_trades"]) - int(base["validation_trades"])
            row["delta_validation_win_rate"] = round(
                float(row["validation_win_rate"]) - float(base["validation_win_rate"]), 6
            )
            row["delta_validation_total_net_pnl"] = round(
                float(row["validation_total_net_pnl"]) - float(base["validation_total_net_pnl"]), 6
            )
            row["delta_recent_total_net_pnl"] = round(
                float(row["recent_total_net_pnl"]) - float(base["recent_total_net_pnl"]), 6
            )
        out.append(row)
    return out


def apply_scale_preview(trades: pd.DataFrame, scale_by_session: dict[str, float] | None) -> pd.DataFrame:
    if scale_by_session is None:
        return trades.copy()
    out = trades.copy()
    out["nested_context_scale"] = out["session_date"].astype(str).map(scale_by_session).fillna(1.0).astype(float)
    out = out[out["nested_context_scale"] > 0.0].copy()
    out["adjusted_net_pnl"] = out["net_pnl"] * out["nested_context_scale"]
    return out.reset_index(drop=True)


def prefix_metrics(prefix: str, row: dict[str, Any]) -> dict[str, Any]:
    stem = f"{prefix}_" if prefix else ""
    return {f"{stem}{key}": round(value, 6) if isinstance(value, float) else value for key, value in row.items()}


def pass_flags(row: dict[str, Any], args: argparse.Namespace) -> dict[str, bool]:
    flags = {
        "pass_validation_trades": int(row["validation_trades"]) >= int(args.min_validation_trades),
        "pass_validation_win": float(row["validation_win_rate"]) >= float(args.target_win_rate),
        "pass_validation_pnl": float(row["validation_total_net_pnl"]) > 0.0,
        "pass_validation_worst_day": float(row["validation_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6,
        "pass_recent_pnl": float(row["recent_total_net_pnl"]) > 0.0,
    }
    flags["manufacturing_pass"] = all(flags.values())
    return flags


def fold_candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("eligible_for_selection", False)),
        int(row.get("train_positive_delta_scenarios", 0)),
        float(row.get("train_min_delta_net", 0.0)),
        float(row.get("train_sum_delta_net", 0.0)),
        float(row.get("train_min_win_rate", 0.0)),
        int(row.get("train_min_trades", 0)),
        -int(row.get("train_fail_orders", 0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    selected = [row for row in summary["fold_selection_rows"] if row["candidate_id"] != "baseline"]
    downscaled = sum(1 for row in summary["fold_selection_rows"] if row["candidate_id"] != "baseline")
    lines = [
        "# TQQQ Nested Selected-Trade Extended Context Gate",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['audit']['orders']}`",
        f"- history features: `{summary['audit']['history_features']}`",
        f"- folds: {summary['fold_count']}",
        f"- candidates per fold: {summary['candidate_count']}",
        f"- non-baseline selected folds: {downscaled}",
        f"- one order per session: `{summary['audit']['one_order_per_session']}`",
        f"- gate family selected inside each fold: `{summary['audit']['gate_family_selected_inside_each_fold']}`",
        "",
        "## Fold Selection",
        "",
        "| fold | test window | selected candidate | train pass/fail | train min trades | train min delta | train sum delta |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in summary["fold_selection_rows"]:
        lines.append(
            f"| {row['wf_fold']} | {row['wf_test_start']} to {row['wf_test_end']} | "
            f"`{row['candidate_id']}` | {row['train_pass_orders']}/{row['train_fail_orders']} | "
            f"{row['train_min_trades']} | ${row['train_min_delta_net']:,.2f} | "
            f"${row['train_sum_delta_net']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Scenario Preview",
            "",
            "| scenario | baseline valid trades | baseline valid win | baseline valid net | nested valid trades | nested valid win | nested valid net | delta valid net | recent delta | pass |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    base = {row["scenario_label"]: row for row in summary["baseline_rows"]}
    for row in summary["nested_preview_rows"]:
        base_row = base[row["scenario_label"]]
        lines.append(
            f"| `{row['scenario_label']}` | {base_row['validation_trades']} | "
            f"{base_row['validation_win_rate']:.1%} | ${base_row['validation_total_net_pnl']:,.2f} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row.get('delta_validation_total_net_pnl', 0.0):,.2f} | "
            f"${row.get('delta_recent_total_net_pnl', 0.0):,.2f} | `{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Fold-level candidate selection uses only the fold train date range.",
            "- Gate thresholds still come from each selected order's reconstructed walk-forward train window.",
            "- The output order file only changes `wf_position_scale`; it does not retrain, re-rank, or reveal another same-session entry.",
            "- Scenario preview uses existing stress trade files. Use the nested order file in the manufacturing stress replay for final execution accounting.",
            "",
            "## Files",
            "",
            f"- nested orders: `{summary['outputs']['nested_orders']}`",
            f"- fold selection: `{summary['outputs']['fold_selection']}`",
            f"- candidate rows: `{summary['outputs']['candidate_rows']}`",
            f"- preview scenarios: `{summary['outputs']['nested_preview_scenarios']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    if selected:
        lines.extend(["", "## Selected Non-Baseline Families", ""])
        counts = pd.Series([row["candidate_id"] for row in selected]).value_counts()
        for candidate_id, count in counts.items():
            lines.append(f"- `{candidate_id}`: {int(count)} folds")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
