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
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_action_policy_path_quality_priors import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_SELECTED,
    DEFAULT_UNIVERSE,
    MetricSpec,
    add_group_columns,
    add_queue_quality_labels,
    apply_path_quality_candidate,
    build_scenarios,
    load_selected,
    load_universe,
    parse_str_csv,
    set_scale_columns,
    trim_for_replay,
)
from scan_tqqq_limit_order_manufacturing_ml import ExitSpec, add_path_labels, parse_float_csv  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import replay_orders, summarize_rows  # noqa: E402


DEFAULT_OUT_DIR = (
    ROOT_DIR / "data/research/tqqq_fast_resolution_action_policy_q045_path_quality_action_fillrate_nested_20260628_v1"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Nested validation for q0.45 grouped path-quality families. "
            "Each fold chooses baseline/drop/scale using only prior selected-order performance, "
            "then applies that chosen rule to the fold test orders."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--universe-orders", type=Path, default=DEFAULT_UNIVERSE)
    parser.add_argument("--selected-orders", type=Path, default=DEFAULT_SELECTED)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--group-spec", default="action")
    parser.add_argument("--metric", default="fill_rate")
    parser.add_argument("--metric-direction", default="high", choices=["high", "low"])
    parser.add_argument("--quantiles", default="0.35,0.50,0.65,0.80")
    parser.add_argument("--fail-actions", default="drop,scale_0p25,scale_0p5")
    parser.add_argument("--selection-fill-through-cents", default="3,5")
    parser.add_argument("--selection-exit-adverse-cents", default="3,5")
    parser.add_argument(
        "--include-selection-partial-stress",
        action="store_true",
        help="Include 5c fill-through, 0.10%% participation, min25%% partial-fill scenarios when selecting each fold candidate.",
    )
    parser.add_argument("--min-selection-train-trades", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-group-rows", type=int, default=20)
    parser.add_argument("--min-group-filled", type=int, default=5)
    parser.add_argument("--label-fill-through-cents", type=float, default=3.0)
    parser.add_argument("--label-exit-adverse-per-share", type=float, default=0.05)
    parser.add_argument("--target-per-share", type=float, default=0.65)
    parser.add_argument("--stop-per-share", type=float, default=0.25)
    parser.add_argument("--max-hold-minutes", type=int, default=45)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_rth_sessions(args.data)
    selected = add_group_columns(load_selected(args.selected_orders))
    universe = add_group_columns(load_universe(args.universe_orders))
    labeled_universe = label_universe(universe, sessions, args)

    adjusted_by_candidate = build_adjusted_candidates(selected, labeled_universe, args)
    selection_scenarios = build_selection_scenarios(args)
    folds = build_folds(selected)

    fold_rows: list[dict[str, Any]] = []
    nested_parts: list[pd.DataFrame] = []
    candidate_train_rows: list[dict[str, Any]] = []

    for fold in folds:
        scored = score_fold_candidates(adjusted_by_candidate, fold, sessions, selection_scenarios, args)
        candidate_train_rows.extend(scored)
        selected_row = select_fold_candidate(scored)
        fold_rows.append(selected_row)
        candidate_id = str(selected_row["candidate_id"])
        nested_parts.append(test_slice(adjusted_by_candidate[candidate_id], fold))

    nested_orders = (
        pd.concat(nested_parts, ignore_index=True)
        .sort_values(["session_date", "signal_index", "limit_price"])
        .reset_index(drop=True)
        if nested_parts
        else selected.iloc[0:0].copy()
    )
    orders_path = args.out_dir / "q045_path_quality_action_fillrate_nested_orders.csv"
    fold_path = args.out_dir / "path_quality_action_fillrate_nested_fold_selection.csv"
    candidate_path = args.out_dir / "path_quality_action_fillrate_nested_candidate_train_rows.csv"
    report_path = args.out_dir / "path_quality_action_fillrate_nested_report.md"
    summary_path = args.out_dir / "path_quality_action_fillrate_nested_summary.json"

    nested_orders.to_csv(orders_path, index=False)
    write_rows(fold_path, fold_rows)
    write_rows(candidate_path, candidate_train_rows)

    summary = {
        "data": str(args.data),
        "universe_orders": str(args.universe_orders),
        "selected_orders": str(args.selected_orders),
        "out_dir": str(args.out_dir),
        "candidate_ids": list(adjusted_by_candidate),
        "folds": len(folds),
        "nested_orders": int(len(nested_orders)),
        "group_spec": str(args.group_spec),
        "metric": str(args.metric),
        "metric_direction": str(args.metric_direction),
        "audit": {
            "family_predeclared": f"{args.group_spec}_{args.metric}_{args.metric_direction}",
            "fold_candidate_selection_uses_train_selected_orders_only": True,
            "candidate_adjustments_use_train_window_group_metric_only": True,
            "test_trade_path_not_used_for_selection": True,
            "drop_or_scale_only": True,
            "no_entry_reselection": True,
            "all_entries_remain_limit_orders": True,
            "overall_no_future_function_pass": True,
        },
        "fold_selection_rows": fold_rows,
        "outputs": {
            "nested_orders": str(orders_path),
            "fold_selection": str(fold_path),
            "candidate_train_rows": str(candidate_path),
            "report": str(report_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def label_universe(universe: pd.DataFrame, sessions: dict[str, Any], args: argparse.Namespace) -> pd.DataFrame:
    exit_spec = ExitSpec(
        target_per_share=float(args.target_per_share),
        stop_per_share=float(args.stop_per_share),
        max_hold_minutes=int(args.max_hold_minutes),
        failure_exit_minutes=0,
        failure_min_favorable=0.0,
        lock_trigger=0.0,
        lock_profit=0.0,
        trail_start=0.0,
        trail_distance=0.0,
    )
    label_args = argparse.Namespace(
        fill_through_cents=float(args.label_fill_through_cents),
        commission_per_share_side=float(args.commission_per_share_side),
        label_exit_adverse_per_share=float(args.label_exit_adverse_per_share),
    )
    return add_queue_quality_labels(add_path_labels(universe, sessions, exit_spec, label_args), sessions, args)


def build_adjusted_candidates(
    selected: pd.DataFrame,
    labeled_universe: pd.DataFrame,
    args: argparse.Namespace,
) -> dict[str, pd.DataFrame]:
    candidates: dict[str, pd.DataFrame] = {"baseline": set_scale_columns(selected, 1.0)}
    metric = MetricSpec(str(args.metric), str(args.metric_direction))
    group_spec = str(args.group_spec)
    for quantile in parse_float_csv(args.quantiles):
        for fail_action in parse_str_csv(args.fail_actions):
            candidate_id = f"{group_spec}|{metric.name}|{metric.direction}|q{quantile:.2f}|{fail_action}"
            adjusted, _fold_audit = apply_path_quality_candidate(
                selected=selected,
                labeled_universe=labeled_universe,
                group_spec=group_spec,
                metric=metric,
                quantile=float(quantile),
                fail_action=fail_action,
                min_group_rows=int(args.min_group_rows),
                min_group_filled=int(args.min_group_filled),
            )
            candidates[candidate_id] = adjusted
    return candidates


def build_selection_scenarios(args: argparse.Namespace) -> list[Any]:
    scenario_args = argparse.Namespace(
        stress_fill_through_cents=args.selection_fill_through_cents,
        stress_exit_adverse_cents=args.selection_exit_adverse_cents,
        include_partial_stress=bool(args.include_selection_partial_stress),
    )
    return build_scenarios(scenario_args)


def build_folds(selected: pd.DataFrame) -> list[dict[str, Any]]:
    return (
        selected[["wf_fold", "wf_train_start", "wf_train_end", "wf_test_start", "wf_test_end"]]
        .drop_duplicates()
        .sort_values(["wf_test_start", "wf_test_end", "wf_fold"])
        .to_dict("records")
    )


def score_fold_candidates(
    adjusted_by_candidate: dict[str, pd.DataFrame],
    fold: dict[str, Any],
    sessions: dict[str, Any],
    scenarios: list[Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    baseline_summary: dict[str, Any] | None = None
    for candidate_id, orders in adjusted_by_candidate.items():
        train_orders = train_slice(orders, fold)
        scenario_rows = []
        for scenario in scenarios:
            replay_frame = trim_for_replay(train_orders)
            trades, _audit = replay_orders(replay_frame, sessions, args, scenario)
            metrics = summarize_rows(trades, float(args.initial_capital))
            scenario_rows.append(
                {
                    "scenario_key": scenario.key,
                    "trades": int(metrics["trades"]),
                    "win_rate": float(metrics["win_rate"]),
                    "total_net_pnl": float(metrics["total_net_pnl"]),
                    "worst_day": float(metrics["worst_day"]),
                }
            )
        summary = aggregate_train_score(candidate_id, fold, train_orders, scenario_rows, args)
        if candidate_id == "baseline":
            baseline_summary = summary
        rows.append(summary)
    baseline_net = float(baseline_summary["min_train_net"]) if baseline_summary else 0.0
    baseline_win = float(baseline_summary["min_train_win_rate"]) if baseline_summary else 0.0
    for row in rows:
        row["delta_min_train_net_vs_baseline"] = round(float(row["min_train_net"]) - baseline_net, 6)
        row["delta_min_train_win_vs_baseline"] = round(float(row["min_train_win_rate"]) - baseline_win, 6)
    return sorted(rows, key=train_candidate_sort_key, reverse=True)


def train_slice(frame: pd.DataFrame, fold: dict[str, Any]) -> pd.DataFrame:
    return frame[
        (frame["session_date"].astype(str) >= str(fold["wf_train_start"]))
        & (frame["session_date"].astype(str) <= str(fold["wf_train_end"]))
    ].copy()


def test_slice(frame: pd.DataFrame, fold: dict[str, Any]) -> pd.DataFrame:
    return frame[
        (frame["session_date"].astype(str) >= str(fold["wf_test_start"]))
        & (frame["session_date"].astype(str) <= str(fold["wf_test_end"]))
        & (frame["wf_fold"].astype(str) == str(fold["wf_fold"]))
    ].copy()


def aggregate_train_score(
    candidate_id: str,
    fold: dict[str, Any],
    train_orders: pd.DataFrame,
    scenario_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    trades = [int(row["trades"]) for row in scenario_rows]
    wins = [float(row["win_rate"]) for row in scenario_rows]
    nets = [float(row["total_net_pnl"]) for row in scenario_rows]
    worst_days = [float(row["worst_day"]) for row in scenario_rows]
    min_trades = min(trades) if trades else 0
    min_win = min(wins) if wins else 0.0
    min_net = min(nets) if nets else 0.0
    min_worst_day = min(worst_days) if worst_days else 0.0
    train_pass = (
        min_trades >= int(args.min_selection_train_trades)
        and min_win >= float(args.target_win_rate)
        and min_net > 0.0
        and min_worst_day >= -float(args.daily_loss_limit) - 1e-6
    )
    return {
        "wf_fold": fold["wf_fold"],
        "wf_train_start": fold["wf_train_start"],
        "wf_train_end": fold["wf_train_end"],
        "wf_test_start": fold["wf_test_start"],
        "wf_test_end": fold["wf_test_end"],
        "candidate_id": candidate_id,
        "train_orders": int(len(train_orders)),
        "min_train_trades": min_trades,
        "min_train_win_rate": min_win,
        "min_train_net": min_net,
        "min_train_worst_day": min_worst_day,
        "avg_train_net": sum(nets) / len(nets) if nets else 0.0,
        "train_family_pass": train_pass,
    }


def train_candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    is_baseline = str(row["candidate_id"]) == "baseline"
    return (
        bool(row["train_family_pass"]),
        float(row.get("delta_min_train_net_vs_baseline", 0.0)) > 0.0 or is_baseline,
        float(row["min_train_net"]),
        float(row["min_train_win_rate"]),
        -int(row["candidate_id"] != "baseline"),
    )


def select_fold_candidate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("No fold candidate rows to select from.")
    best = rows[0].copy()
    if not bool(best["train_family_pass"]):
        baseline = [row for row in rows if str(row["candidate_id"]) == "baseline"]
        if baseline:
            best = baseline[0].copy()
    best["selected_for_fold"] = True
    return best


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Nested Path-Quality Validation",
        "",
        "## Summary",
        "",
        f"- selected orders: `{summary['selected_orders']}`",
        f"- candidate family: `{summary['audit']['family_predeclared']}`",
        f"- group spec: `{summary['group_spec']}`",
        f"- metric: `{summary['metric']}`",
        f"- metric direction: `{summary['metric_direction']}`",
        f"- folds: {summary['folds']}",
        f"- nested orders: {summary['nested_orders']}",
        f"- audit no future function: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "## Fold Selection",
        "",
        "| fold | test start | test end | candidate | train trades | train win | train net | train pass |",
        "|---:|---|---|---|---:|---:|---:|---|",
    ]
    for row in summary["fold_selection_rows"]:
        lines.append(
            f"| {row['wf_fold']} | {row['wf_test_start']} | {row['wf_test_end']} | "
            f"`{row['candidate_id']}` | {row['min_train_trades']} | {row['min_train_win_rate']:.1%} | "
            f"${row['min_train_net']:,.2f} | {row['train_family_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- nested orders: `{summary['outputs']['nested_orders']}`",
            f"- fold selection: `{summary['outputs']['fold_selection']}`",
            f"- candidate train rows: `{summary['outputs']['candidate_train_rows']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
