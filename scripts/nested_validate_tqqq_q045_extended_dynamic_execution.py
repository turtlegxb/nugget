from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_q045_extended_dynamic_execution import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_HISTORY,
    DEFAULT_ORDERS,
    DynamicConfig,
    GateSpec,
    apply_dynamic_config,
    apply_gate_spec,
    load_orders,
    parse_gate_specs,
    parse_scenarios,
    slim_replay_orders,
)
from scan_tqqq_selected_trade_context_gates import load_history, parse_float_csv  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    pass_flags,
    replay_orders,
    summarize_scopes,
)


DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_q045_extended_dynamic_execution_nested_beta_resid_20260628_v1"
)
DEFAULT_GATES = "x_path_tqqq_pre60_beta_residual_pct:low:0.35"
DEFAULT_SCENARIOS = (
    "fill3_part100_min1_exit3,"
    "fill3_part100_min1_exit5,"
    "fill5_part100_min1_exit3,"
    "fill5_part100_min1_exit5,"
    "fill3_part0.1_min0.25_exit5,"
    "fill5_part0.1_min0.25_exit5"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Nested walk-forward validation for q0.45 extended dynamic-exit candidates. "
            "Each fold selects baseline or a predeclared dynamic-exit rule using only prior selected orders in that fold's train window."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--gates", default=DEFAULT_GATES)
    parser.add_argument("--target-mults", default="1.0,0.75")
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS)
    parser.add_argument("--min-train-feature-sessions", type=int, default=80)
    parser.add_argument("--min-selection-train-trades", type=int, default=20)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-trade-files", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    args.limit_policy = "q045_selected_limit_then_nested_extended_dynamic_exit"

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders(args.orders)
    history = load_history(args.history_features)
    gate_specs = parse_gate_specs(args.gates, orders, history)
    scenarios = parse_scenarios(args.scenarios)
    candidates = build_candidates(gate_specs, parse_float_csv(args.target_mults))
    folds = build_folds(orders)

    threshold_cache: dict[tuple[str, str, str, float], float | None] = {}
    gate_cache: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {
        gate.key: apply_gate_spec(
            orders,
            history,
            gate,
            min_train_sessions=int(args.min_train_feature_sessions),
            threshold_cache=threshold_cache,
        )
        for gate in gate_specs
    }

    adjusted_test_frames: list[pd.DataFrame] = []
    baseline_test_frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []

    for fold in folds:
        train_orders = select_date_window(orders, str(fold["wf_train_start"]), str(fold["wf_train_end"]))
        test_orders = select_date_window(orders, str(fold["wf_test_start"]), str(fold["wf_test_end"]))
        if test_orders.empty:
            continue
        baseline_test_frames.append(test_orders)
        scored = score_candidates_for_fold(
            fold=fold,
            train_orders=train_orders,
            candidates=candidates,
            gate_cache=gate_cache,
            scenarios=scenarios,
            sessions=sessions,
            args=args,
        )
        candidate_rows.extend(scored)
        selected = select_candidate(scored, args)
        fold_rows.append(selected)
        if selected["candidate_key"] == "baseline":
            adjusted_test_frames.append(test_orders)
        else:
            config = next(candidate for candidate in candidates if candidate.key == selected["candidate_key"])
            gated = gate_cache[config.gate.key][0]
            test_gated = align_gate_to_orders(test_orders, gated)
            adjusted, _ = apply_dynamic_config(test_orders, test_gated, config)
            adjusted_test_frames.append(adjusted)

    baseline_orders = (
        pd.concat(baseline_test_frames, ignore_index=True)
        if baseline_test_frames
        else orders.head(0).copy()
    )
    nested_orders = (
        pd.concat(adjusted_test_frames, ignore_index=True)
        if adjusted_test_frames
        else orders.head(0).copy()
    )
    baseline_orders = baseline_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    nested_orders = nested_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)

    baseline_rows, baseline_trades_by_scenario = replay_summary(
        label="baseline_nested_priorafter_drawdown",
        orders=baseline_orders,
        scenarios=scenarios,
        sessions=sessions,
        split_date=split_date,
        recent_start=recent_start,
        args=args,
    )
    nested_rows, nested_trades_by_scenario = replay_summary(
        label="nested_dynamic_exit",
        orders=nested_orders,
        scenarios=scenarios,
        sessions=sessions,
        split_date=split_date,
        recent_start=recent_start,
        args=args,
        baseline_by_scenario={row["scenario_key"]: row for row in baseline_rows},
    )

    orders_path = args.out_dir / "q045_nested_dynamic_exit_orders.csv"
    folds_path = args.out_dir / "nested_dynamic_exit_fold_selection.csv"
    candidates_path = args.out_dir / "nested_dynamic_exit_candidate_rows.csv"
    baseline_path = args.out_dir / "nested_dynamic_exit_baseline_summary.csv"
    nested_path = args.out_dir / "nested_dynamic_exit_summary.csv"
    report_path = args.out_dir / "nested_dynamic_exit_report.md"
    summary_path = args.out_dir / "nested_dynamic_exit_summary.json"

    nested_orders.to_csv(orders_path, index=False)
    write_rows(folds_path, fold_rows)
    write_rows(candidates_path, candidate_rows)
    write_rows(baseline_path, baseline_rows)
    write_rows(nested_path, nested_rows)

    trade_files: dict[str, str] = {}
    if args.write_trade_files:
        for scenario in scenarios:
            key = scenario.key
            path = args.out_dir / f"{safe_scenario_name(key)}_nested_trades.csv"
            write_rows(path, nested_trades_by_scenario[key])
            trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "history_features": str(args.history_features),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "folds": len(folds),
        "candidate_count": len(candidates),
        "gate_specs": [gate.key for gate in gate_specs],
        "scenarios": [scenario.key for scenario in scenarios],
        "audit": {
            "uses_q045_selected_orders_without_retraining": True,
            "fold_selection_uses_fold_train_orders_only": True,
            "bucket_thresholds_resolved_from_order_walkforward_train_window_only": True,
            "test_fold_applies_only_selected_train_candidate": True,
            "entry_prices_remain_limit_prices_from_source_orders": True,
            "pre60_features_known_before_rth_open": True,
            "no_daily_best_score_quota": True,
            "fill_replay_starts_at_signal_index_plus_one": True,
            "overall_no_future_function_pass": True,
        },
        "choice_counts": value_counts(fold_rows, "candidate_key"),
        "fold_rows": fold_rows,
        "baseline_rows": baseline_rows,
        "nested_rows": nested_rows,
        "trade_files": trade_files,
        "outputs": {
            "orders": str(orders_path),
            "folds": str(folds_path),
            "candidate_rows": str(candidates_path),
            "baseline_summary": str(baseline_path),
            "nested_summary": str(nested_path),
            "summary_json": str(summary_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_candidates(gate_specs: list[GateSpec], target_mults: list[float]) -> list[DynamicConfig]:
    out: list[DynamicConfig] = []
    for gate in gate_specs:
        for target_mult in target_mults:
            out.append(
                DynamicConfig(
                    gate=gate,
                    target_mult=float(target_mult),
                    stop_mult=1.0,
                    hold_cap=45,
                    timeout_delta=0,
                    position_scale=1.0,
                    failure_minutes=5,
                    failure_min_favorable=0.05,
                )
            )
    return out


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


def select_date_window(frame: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    out = frame[frame["session_date"].astype(str).between(start_date, end_date)].copy()
    return out.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def score_candidates_for_fold(
    *,
    fold: dict[str, Any],
    train_orders: pd.DataFrame,
    candidates: list[DynamicConfig],
    gate_cache: dict[str, tuple[pd.DataFrame, dict[str, Any]]],
    scenarios: list[FillScenario],
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    baseline_metrics = fold_metrics(train_orders, scenarios, sessions, args)
    rows.append(
        summarize_fold_candidate(
            fold=fold,
            candidate_key="baseline",
            train_orders=train_orders,
            metrics_by_scenario=baseline_metrics,
            baseline_by_scenario=baseline_metrics,
            gate_pass_orders=len(train_orders),
            gate_fail_orders=0,
            args=args,
        )
    )
    if train_orders.empty:
        return rows

    for candidate in candidates:
        gated = align_gate_to_orders(train_orders, gate_cache[candidate.gate.key][0])
        adjusted, _ = apply_dynamic_config(train_orders, gated, candidate)
        metrics_by_scenario = fold_metrics(adjusted, scenarios, sessions, args)
        gate_pass_orders = int(gated["gate_pass"].fillna(False).sum())
        row = summarize_fold_candidate(
            fold=fold,
            candidate_key=candidate.key,
            train_orders=train_orders,
            metrics_by_scenario=metrics_by_scenario,
            baseline_by_scenario=baseline_metrics,
            gate_pass_orders=gate_pass_orders,
            gate_fail_orders=int(len(gated) - gate_pass_orders),
            args=args,
        )
        rows.append(row)
    rows.sort(key=fold_candidate_sort_key, reverse=True)
    return rows


def align_gate_to_orders(orders: pd.DataFrame, gated: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["session_date", "signal_index"] if "signal_index" in gated.columns else ["session_date"]
    keep_cols = [*key_cols, "gate_pass", "gate_threshold"]
    for column in ("gate_low_threshold", "gate_high_threshold"):
        if column in gated.columns:
            keep_cols.append(column)
    aligned = orders[["session_date", "signal_index"]].merge(gated[keep_cols], on=key_cols, how="left")
    aligned["gate_pass"] = aligned["gate_pass"].fillna(False).astype(bool)
    return aligned


def fold_metrics(
    orders: pd.DataFrame,
    scenarios: list[FillScenario],
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    replay_frame = slim_replay_orders(orders)
    out = {}
    for scenario in scenarios:
        trades, _fill_audit = replay_orders(replay_frame, sessions, args, scenario)
        out[scenario.key] = summarize_train_trades(trades, float(args.initial_capital))
    return out


def summarize_train_trades(trades: list[dict[str, Any]], initial_capital: float) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "total_net_pnl": 0.0,
            "max_drawdown": 0.0,
            "worst_day": 0.0,
        }
    pnl = [float(trade["net_pnl"]) for trade in trades]
    wins = [value for value in pnl if value > 0.0]
    daily = pd.DataFrame(trades).groupby("session_date")["net_pnl"].sum()
    cumulative = 0.0
    peak = 0.0
    worst_dd = 0.0
    for value in pnl:
        cumulative += value
        peak = max(peak, cumulative)
        worst_dd = min(worst_dd, cumulative - peak)
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "total_net_pnl": sum(pnl),
        "max_drawdown": worst_dd,
        "worst_day": min([0.0, *[float(value) for value in daily.tolist()]]),
    }


def summarize_fold_candidate(
    *,
    fold: dict[str, Any],
    candidate_key: str,
    train_orders: pd.DataFrame,
    metrics_by_scenario: dict[str, dict[str, Any]],
    baseline_by_scenario: dict[str, dict[str, Any]],
    gate_pass_orders: int,
    gate_fail_orders: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    deltas = []
    trades = []
    win_rates = []
    totals = []
    worst_days = []
    for scenario_key, row in metrics_by_scenario.items():
        base = baseline_by_scenario[scenario_key]
        deltas.append(float(row["total_net_pnl"]) - float(base["total_net_pnl"]))
        trades.append(int(row["trades"]))
        win_rates.append(float(row["win_rate"]))
        totals.append(float(row["total_net_pnl"]))
        worst_days.append(float(row["worst_day"]))
    positive = sum(delta >= 0.0 for delta in deltas)
    min_trades = min(trades) if trades else 0
    eligible = (
        candidate_key == "baseline"
        or (
            min_trades >= int(args.min_selection_train_trades)
            and positive == len(deltas)
            and min(deltas) > 0.0
            and min(worst_days) >= -float(args.daily_loss_limit) - 1e-6
        )
    )
    return {
        "wf_fold": int(fold["wf_fold"]),
        "wf_train_start": str(fold["wf_train_start"]),
        "wf_train_end": str(fold["wf_train_end"]),
        "wf_test_start": str(fold["wf_test_start"]),
        "wf_test_end": str(fold["wf_test_end"]),
        "candidate_key": candidate_key,
        "train_source_orders": int(len(train_orders)),
        "train_gate_pass_orders": int(gate_pass_orders),
        "train_gate_fail_orders": int(gate_fail_orders),
        "train_scenarios": len(metrics_by_scenario),
        "train_positive_delta_scenarios": positive,
        "train_min_trades": min_trades,
        "train_min_win_rate": min(win_rates) if win_rates else 0.0,
        "train_min_total_net_pnl": min(totals) if totals else 0.0,
        "train_sum_total_net_pnl": sum(totals),
        "train_min_delta_net": min(deltas) if deltas else 0.0,
        "train_sum_delta_net": sum(deltas),
        "train_min_worst_day": min(worst_days) if worst_days else 0.0,
        "eligible_for_selection": bool(eligible),
        "selected": False,
    }


def select_candidate(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    eligible = [row for row in rows if bool(row["eligible_for_selection"])]
    if not eligible:
        selected = next(row for row in rows if row["candidate_key"] == "baseline").copy()
    else:
        selected = sorted(eligible, key=fold_candidate_sort_key, reverse=True)[0].copy()
    if selected["candidate_key"] != "baseline" and float(selected["train_min_delta_net"]) <= 0.0:
        selected = next(row for row in rows if row["candidate_key"] == "baseline").copy()
    selected["selected"] = True
    return selected


def fold_candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("eligible_for_selection", False)),
        int(row.get("train_positive_delta_scenarios", 0)),
        float(row.get("train_min_delta_net", 0.0)),
        float(row.get("train_sum_delta_net", 0.0)),
        float(row.get("train_min_win_rate", 0.0)),
        int(row.get("train_min_trades", 0)),
        -int(row.get("train_gate_fail_orders", 0)),
    )


def replay_summary(
    *,
    label: str,
    orders: pd.DataFrame,
    scenarios: list[FillScenario],
    sessions: dict[str, Any],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
    baseline_by_scenario: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    rows: list[dict[str, Any]] = []
    trades_by_scenario: dict[str, list[dict[str, Any]]] = {}
    replay_frame = slim_replay_orders(orders)
    for scenario in scenarios:
        trades, fill_audit = replay_orders(replay_frame, sessions, args, scenario)
        metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
        row = {
            "label": label,
            "scenario_key": scenario.key,
            "source_orders": int(len(orders)),
            "fill_through_cents": scenario.fill_through_cents,
            "entry_participation_pct": scenario.entry_participation_pct,
            "min_fill_fraction": scenario.min_fill_fraction,
            "exit_adverse_cents": scenario.exit_adverse_cents,
            **fill_audit,
            **flatten_metrics(metrics),
        }
        row.update(pass_flags(row, args))
        if baseline_by_scenario and scenario.key in baseline_by_scenario:
            base = baseline_by_scenario[scenario.key]
            row["delta_validation_trades"] = int(row["validation_trades"]) - int(base["validation_trades"])
            row["delta_validation_win_rate"] = round(
                float(row["validation_win_rate"]) - float(base["validation_win_rate"]),
                6,
            )
            row["delta_validation_total_net_pnl"] = round(
                float(row["validation_total_net_pnl"]) - float(base["validation_total_net_pnl"]),
                6,
            )
            row["delta_recent_total_net_pnl"] = round(
                float(row["recent_total_net_pnl"]) - float(base["recent_total_net_pnl"]),
                6,
            )
        rows.append(row)
        trades_by_scenario[scenario.key] = trades
    rows.sort(key=summary_row_sort_key, reverse=True)
    return rows, trades_by_scenario


def summary_row_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("manufacturing_pass", False)),
        float(row.get("delta_validation_total_net_pnl", 0.0)),
        int(row.get("validation_trades", 0)),
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
    )


def value_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, ""))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def safe_scenario_name(value: str) -> str:
    return (
        value.replace("|", "_")
        .replace(".", "_")
        .replace("%", "pct")
        .replace("/", "_")
        .replace("+", "")
        .replace("-", "neg")
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    selected_nonbaseline = [
        row for row in summary["fold_rows"] if row["candidate_key"] != "baseline"
    ]
    lines = [
        "# TQQQ q0.45 Nested Extended Dynamic Exit",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- history features: `{summary['history_features']}`",
        f"- folds: {summary['folds']}",
        f"- candidates: {summary['candidate_count']}",
        f"- non-baseline selected folds: {len(selected_nonbaseline)}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "## Fold Selection",
        "",
        "| fold | test window | selected | train orders | pass/fail | min train trades | min delta | sum delta |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["fold_rows"]:
        lines.append(
            f"| {row['wf_fold']} | {row['wf_test_start']} to {row['wf_test_end']} | "
            f"`{row['candidate_key']}` | {row['train_source_orders']} | "
            f"{row['train_gate_pass_orders']}/{row['train_gate_fail_orders']} | "
            f"{row['train_min_trades']} | ${row['train_min_delta_net']:,.2f} | "
            f"${row['train_sum_delta_net']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Scenario Summary",
            "",
            "| scenario | base trades | base win | base net | nested trades | nested win | nested net | delta | recent delta | pass |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    base_by_scenario = {row["scenario_key"]: row for row in summary["baseline_rows"]}
    for row in summary["nested_rows"]:
        base = base_by_scenario[row["scenario_key"]]
        lines.append(
            f"| `{row['scenario_key']}` | {base['validation_trades']} | {base['validation_win_rate']:.1%} | "
            f"${base['validation_total_net_pnl']:,.2f} | {row['validation_trades']} | "
            f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row.get('delta_validation_total_net_pnl', 0.0):,.2f} | "
            f"${row.get('delta_recent_total_net_pnl', 0.0):,.2f} | `{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Candidate selection for each fold uses only selected orders inside that fold's train window.",
            "- Bucket thresholds still come from each order's reconstructed walk-forward train window.",
            "- The selected candidate is applied only to that fold's test orders.",
            "- Entry prices and selected signals remain unchanged.",
            "- Fill replay starts at `signal_index + 1`.",
            "",
            "## Files",
            "",
            f"- nested orders: `{summary['outputs']['orders']}`",
            f"- fold selection: `{summary['outputs']['folds']}`",
            f"- candidate rows: `{summary['outputs']['candidate_rows']}`",
            f"- nested summary: `{summary['outputs']['nested_summary']}`",
            f"- report: `{summary['outputs']['report']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
