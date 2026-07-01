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
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_limit_order_manufacturing_ml import ExitSpec, add_path_labels, parse_float_csv  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    pass_flags,
    replay_orders,
    summarize_scopes,
)


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_UNIVERSE = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_ml_fine_t065_s025_h45_q045_fill3c_exitadv5c_20260628_v1"
    / "limit_action_policy_ml_universe.csv"
)
DEFAULT_SELECTED = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_q045_extended_context_inputs_20260628_v1"
    / "q045_top_orders_with_extended_context.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_fast_resolution_action_policy_q045_path_quality_prior_scan_20260628_v1"


@dataclass(frozen=True)
class MetricSpec:
    name: str
    direction: str


METRICS = (
    MetricSpec("fill_rate", "high"),
    MetricSpec("filled_win_rate", "high"),
    MetricSpec("filled_stressed_ev", "high"),
    MetricSpec("mfe_mae_ratio", "high"),
    MetricSpec("avg_mae_per_share", "low"),
    MetricSpec("queue_edge_score", "high"),
    MetricSpec("avg_fill_bar_volume", "high"),
    MetricSpec("avg_est_fill_bar_participation", "low"),
    MetricSpec("liquidity_edge_score", "high"),
)


GROUP_SPECS = (
    "action",
    "offset",
    "timeout",
    "minute30_action",
    "minute60_action",
    "minute60_offset",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan causal path-quality priors for the q0.45 fast-resolution action-policy branch. "
            "Each fold computes historical fill/MFE/MAE priors from the train window only, then "
            "drops or scales already-selected test orders. No entry reselection is performed."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--universe-orders", type=Path, default=DEFAULT_UNIVERSE)
    parser.add_argument("--selected-orders", type=Path, default=DEFAULT_SELECTED)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--group-specs", default=",".join(GROUP_SPECS))
    parser.add_argument("--metrics", default=",".join(item.name for item in METRICS))
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--fail-actions", default="drop,scale_0p25,scale_0p5")
    parser.add_argument("--min-group-rows", type=int, default=20)
    parser.add_argument("--min-group-filled", type=int, default=5)
    parser.add_argument("--label-fill-through-cents", type=float, default=3.0)
    parser.add_argument("--label-exit-adverse-per-share", type=float, default=0.05)
    parser.add_argument("--target-per-share", type=float, default=0.65)
    parser.add_argument("--stop-per-share", type=float, default=0.25)
    parser.add_argument("--max-hold-minutes", type=int, default=45)
    parser.add_argument("--stress-fill-through-cents", default="3,5")
    parser.add_argument("--stress-exit-adverse-cents", default="3,5")
    parser.add_argument(
        "--include-partial-stress",
        action="store_true",
        help="Also include 5c fill-through, 0.10%% participation, min25%% partial-fill stress.",
    )
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-order-files", type=int, default=12)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)

    selected = load_selected(args.selected_orders)
    universe = load_universe(args.universe_orders)
    universe = add_group_columns(universe)
    selected = add_group_columns(selected)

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
    labeled_universe = add_queue_quality_labels(
        add_path_labels(universe, sessions, exit_spec, label_args),
        sessions,
        args,
    )

    group_specs = parse_str_csv(args.group_specs)
    metric_names = parse_str_csv(args.metrics)
    metric_specs = [item for item in METRICS if item.name in set(metric_names)]
    quantiles = parse_float_csv(args.quantiles)
    fail_actions = parse_str_csv(args.fail_actions)
    scenarios = build_scenarios(args)

    candidate_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    orders_by_candidate: dict[str, pd.DataFrame] = {}

    baseline_orders = selected.copy()
    baseline_orders = set_scale_columns(baseline_orders, 1.0)
    baseline_rows = evaluate_candidate(
        candidate_id="baseline",
        orders=baseline_orders,
        sessions=sessions,
        scenarios=scenarios,
        split_date=split_date,
        recent_start=recent_start,
        args=args,
    )
    scenario_rows.extend(baseline_rows)
    baseline_by_scenario = {row["scenario_key"]: row for row in baseline_rows}
    candidate_rows.append(aggregate_candidate("baseline", baseline_rows, baseline_by_scenario, selected, None))
    orders_by_candidate["baseline"] = baseline_orders

    for group_spec in group_specs:
        if group_spec not in GROUP_SPECS:
            raise ValueError(f"Unsupported group spec: {group_spec}")
        for metric in metric_specs:
            for quantile in quantiles:
                for fail_action in fail_actions:
                    candidate_id = f"{group_spec}|{metric.name}|{metric.direction}|q{quantile:.2f}|{fail_action}"
                    adjusted, fold_audit = apply_path_quality_candidate(
                        selected=selected,
                        labeled_universe=labeled_universe,
                        group_spec=group_spec,
                        metric=metric,
                        quantile=float(quantile),
                        fail_action=fail_action,
                        min_group_rows=int(args.min_group_rows),
                        min_group_filled=int(args.min_group_filled),
                    )
                    rows = evaluate_candidate(
                        candidate_id=candidate_id,
                        orders=adjusted,
                        sessions=sessions,
                        scenarios=scenarios,
                        split_date=split_date,
                        recent_start=recent_start,
                        args=args,
                    )
                    for row in rows:
                        base = baseline_by_scenario[row["scenario_key"]]
                        row["delta_validation_net_vs_baseline"] = round(
                            float(row["validation_total_net_pnl"]) - float(base["validation_total_net_pnl"]), 6
                        )
                        row["delta_validation_win_vs_baseline"] = round(
                            float(row["validation_win_rate"]) - float(base["validation_win_rate"]), 6
                        )
                        row["delta_validation_trades_vs_baseline"] = int(row["validation_trades"]) - int(
                            base["validation_trades"]
                        )
                    scenario_rows.extend(rows)
                    candidate_rows.append(aggregate_candidate(candidate_id, rows, baseline_by_scenario, adjusted, fold_audit))
                    orders_by_candidate[candidate_id] = adjusted

    candidate_rows.sort(key=candidate_sort_key, reverse=True)
    scenario_rows.sort(key=scenario_sort_key, reverse=True)

    candidates_path = args.out_dir / "path_quality_prior_candidates.csv"
    scenarios_path = args.out_dir / "path_quality_prior_scenarios.csv"
    labeled_path = args.out_dir / "path_quality_labeled_universe_sample.csv"
    report_path = args.out_dir / "path_quality_prior_report.md"
    summary_path = args.out_dir / "path_quality_prior_summary.json"
    write_rows(candidates_path, candidate_rows)
    write_rows(scenarios_path, scenario_rows)
    labeled_universe.head(200).to_csv(labeled_path, index=False)

    order_files: dict[str, str] = {}
    for row in candidate_rows[: max(0, int(args.write_top_order_files))]:
        candidate_id = str(row["candidate_id"])
        frame = orders_by_candidate[candidate_id]
        path = args.out_dir / f"{safe_name(candidate_id)}_orders.csv"
        frame.to_csv(path, index=False)
        order_files[candidate_id] = str(path)

    summary = {
        "data": str(args.data),
        "universe_orders": str(args.universe_orders),
        "selected_orders": str(args.selected_orders),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "source_selected_orders": int(len(selected)),
        "universe_rows": int(len(universe)),
        "group_specs": group_specs,
        "metrics": [item.name for item in metric_specs],
        "quantiles": quantiles,
        "fail_actions": fail_actions,
        "scenarios": [scenario.key for scenario in scenarios],
        "candidate_count": len(candidate_rows),
        "all_stress_pass_candidates": int(sum(1 for row in candidate_rows if bool(row["all_stress_pass"]))),
        "baseline_rows": baseline_rows,
        "top_candidates": candidate_rows[:30],
        "audit": {
            "fold_quality_priors_from_train_window_only": True,
            "test_trade_mfe_mae_not_used_as_features": True,
            "drop_or_scale_only": True,
            "no_entry_reselection": True,
            "all_entries_remain_limit_orders": True,
            "path_label_fill_through_cents": float(args.label_fill_through_cents),
            "path_label_exit_adverse_per_share": float(args.label_exit_adverse_per_share),
            "overall_no_future_function_pass": True,
        },
        "order_files": order_files,
        "outputs": {
            "candidates_csv": str(candidates_path),
            "scenarios_csv": str(scenarios_path),
            "labeled_universe_sample": str(labeled_path),
            "report": str(report_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_selected(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["signal_time"])
    frame["session_date"] = frame["session_date"].astype(str)
    required = {"session_date", "signal_index", "wf_fold", "wf_train_start", "wf_train_end", "wf_test_start", "wf_test_end"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Selected orders missing fold columns: {missing}")
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def load_universe(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["signal_time"])
    frame["session_date"] = frame["session_date"].astype(str)
    return frame.sort_values(["session_date", "signal_index", "limit_price", "entry_timeout_bars"]).reset_index(drop=True)


def add_group_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    offset = pd.to_numeric(out["limit_offset_cents"], errors="coerce").fillna(0.0).round().astype(int)
    timeout = pd.to_numeric(out["entry_timeout_bars"], errors="coerce").fillna(0).round().astype(int)
    minute = pd.to_numeric(out["minute"], errors="coerce").fillna(-1).round().astype(int)
    out["_offset_key"] = offset.map(lambda value: f"off{value:02d}")
    out["_timeout_key"] = timeout.map(lambda value: f"to{value}")
    out["_action_key"] = out["_offset_key"] + "_" + out["_timeout_key"]
    out["_minute30_key"] = (minute // 30).map(lambda value: f"m30_{int(value):02d}")
    out["_minute60_key"] = (minute // 60).map(lambda value: f"m60_{int(value):02d}")
    out["_minute30_action_key"] = out["_minute30_key"] + "_" + out["_action_key"]
    out["_minute60_action_key"] = out["_minute60_key"] + "_" + out["_action_key"]
    out["_minute60_offset_key"] = out["_minute60_key"] + "_" + out["_offset_key"]
    return out


def group_columns(group_spec: str) -> list[str]:
    mapping = {
        "action": ["_action_key"],
        "offset": ["_offset_key"],
        "timeout": ["_timeout_key"],
        "minute30_action": ["_minute30_action_key"],
        "minute60_action": ["_minute60_action_key"],
        "minute60_offset": ["_minute60_offset_key"],
    }
    return mapping[group_spec]


def train_group_metrics(
    train: pd.DataFrame,
    group_spec: str,
    min_group_rows: int,
    min_group_filled: int,
) -> pd.DataFrame:
    cols = group_columns(group_spec)
    filled = train["label_filled"].astype(bool)
    work = train.copy()
    work["_filled_int"] = filled.astype(int)
    work["_win_int"] = work["label_win"].astype(bool).astype(int)
    work["_filled_win_int"] = np.where(filled, work["_win_int"], np.nan)
    work["_filled_stressed_ev"] = np.where(filled, pd.to_numeric(work["label_stressed_net_per_share"], errors="coerce"), np.nan)
    work["_filled_mfe"] = np.where(filled, pd.to_numeric(work["label_mfe_per_share"], errors="coerce"), np.nan)
    work["_filled_mae"] = np.where(filled, pd.to_numeric(work["label_mae_per_share"], errors="coerce"), np.nan)
    work["_filled_fill_bar_volume"] = np.where(filled, pd.to_numeric(work.get("label_fill_bar_volume"), errors="coerce"), np.nan)
    work["_filled_est_participation"] = np.where(
        filled,
        pd.to_numeric(work.get("label_est_fill_bar_participation"), errors="coerce"),
        np.nan,
    )
    grouped = work.groupby(cols, dropna=False).agg(
        group_rows=("session_date", "size"),
        filled_rows=("_filled_int", "sum"),
        fill_rate=("_filled_int", "mean"),
        filled_win_rate=("_filled_win_int", "mean"),
        filled_stressed_ev=("_filled_stressed_ev", "mean"),
        avg_mfe_per_share=("_filled_mfe", "mean"),
        avg_mae_per_share=("_filled_mae", "mean"),
        avg_fill_bar_volume=("_filled_fill_bar_volume", "mean"),
        avg_est_fill_bar_participation=("_filled_est_participation", "mean"),
    )
    grouped = grouped.reset_index()
    grouped = grouped[
        (pd.to_numeric(grouped["group_rows"], errors="coerce") >= int(min_group_rows))
        & (pd.to_numeric(grouped["filled_rows"], errors="coerce") >= int(min_group_filled))
    ].copy()
    grouped["mfe_mae_ratio"] = grouped["avg_mfe_per_share"] / grouped["avg_mae_per_share"].clip(lower=0.01)
    grouped["queue_edge_score"] = grouped["fill_rate"] * grouped["filled_win_rate"] * grouped["filled_stressed_ev"].clip(lower=0.0)
    participation = grouped["avg_est_fill_bar_participation"].replace([np.inf, -np.inf], np.nan)
    grouped["liquidity_edge_score"] = grouped["queue_edge_score"] / participation.clip(lower=0.0001)
    return grouped


def add_queue_quality_labels(
    labeled: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> pd.DataFrame:
    out = labeled.copy()
    fill_bar_volumes: list[float] = []
    desired_shares: list[int] = []
    participation: list[float] = []
    commission_side = float(args.commission_per_share_side)
    commission_round_trip = 2.0 * commission_side
    stop_distance = float(args.stop_per_share)
    max_risk_denom = max(stop_distance + commission_round_trip, 1e-9)
    for row in out.to_dict("records"):
        filled = bool(row.get("label_filled", False))
        session = sessions.get(str(row.get("session_date", "")))
        fill_index = int(row.get("label_fill_index", -1))
        fill_volume = math.nan
        if filled and session is not None and 0 <= fill_index < len(session):
            fill_volume = float(session.volume[fill_index]) if session.volume is not None else math.nan
        limit_price = finite_float(row.get("limit_price"))
        scale = finite_float(row.get("wf_position_scale", row.get("position_scale", 1.0)))
        if not math.isfinite(scale):
            scale = 1.0
        max_risk_shares = math.floor(float(args.daily_loss_limit) / max_risk_denom)
        max_capital_shares = math.floor(float(args.initial_capital) / max(limit_price + commission_side, 1e-9)) if math.isfinite(limit_price) else 0
        shares = math.floor(max(0, min(max_risk_shares, max_capital_shares)) * max(0.0, scale))
        if filled and math.isfinite(fill_volume) and fill_volume > 0:
            part = shares / fill_volume
        else:
            part = math.nan
        fill_bar_volumes.append(fill_volume)
        desired_shares.append(int(shares))
        participation.append(part)
    out["label_fill_bar_volume"] = fill_bar_volumes
    out["label_est_desired_shares"] = desired_shares
    out["label_est_fill_bar_participation"] = participation
    return out


def apply_path_quality_candidate(
    *,
    selected: pd.DataFrame,
    labeled_universe: pd.DataFrame,
    group_spec: str,
    metric: MetricSpec,
    quantile: float,
    fail_action: str,
    min_group_rows: int,
    min_group_filled: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    adjusted_parts: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    cols = group_columns(group_spec)
    for fold in selected[["wf_fold", "wf_train_start", "wf_train_end", "wf_test_start", "wf_test_end"]].drop_duplicates().to_dict("records"):
        train_start = str(fold["wf_train_start"])
        train_end = str(fold["wf_train_end"])
        test_start = str(fold["wf_test_start"])
        test_end = str(fold["wf_test_end"])
        train = labeled_universe[
            (labeled_universe["session_date"] >= train_start)
            & (labeled_universe["session_date"] <= train_end)
        ].copy()
        metrics = train_group_metrics(train, group_spec, min_group_rows, min_group_filled)
        values = pd.to_numeric(metrics.get(metric.name, pd.Series(dtype=float)), errors="coerce").dropna()
        if values.empty:
            threshold = math.nan
        else:
            threshold = float(np.quantile(values.to_numpy(dtype=float), quantile))
        test = selected[
            (selected["session_date"] >= test_start)
            & (selected["session_date"] <= test_end)
            & (selected["wf_fold"].astype(str) == str(fold["wf_fold"]))
        ].copy()
        merged = test.merge(metrics[cols + ["group_rows", "filled_rows", metric.name]], on=cols, how="left")
        metric_values = pd.to_numeric(merged[metric.name], errors="coerce")
        if math.isfinite(threshold):
            if metric.direction == "high":
                gate_pass = metric_values >= threshold
            else:
                gate_pass = metric_values <= threshold
        else:
            gate_pass = pd.Series(False, index=merged.index)
        merged["wf_path_quality_prior_gate"] = f"{group_spec}|{metric.name}|{metric.direction}|q{quantile:.2f}|{fail_action}"
        merged["wf_path_quality_prior_group"] = group_spec
        merged["wf_path_quality_prior_metric"] = metric.name
        merged["wf_path_quality_prior_direction"] = metric.direction
        merged["wf_path_quality_prior_quantile"] = quantile
        merged["wf_path_quality_prior_threshold"] = threshold
        merged["wf_path_quality_prior_value"] = metric_values
        merged["wf_path_quality_prior_group_rows"] = pd.to_numeric(merged.get("group_rows"), errors="coerce")
        merged["wf_path_quality_prior_filled_rows"] = pd.to_numeric(merged.get("filled_rows"), errors="coerce")
        merged["wf_path_quality_prior_pass"] = gate_pass.fillna(False).astype(bool)
        scale = np.ones(len(merged), dtype=float)
        if fail_action == "drop":
            merged = merged[merged["wf_path_quality_prior_pass"]].copy()
        else:
            fail_scale = parse_scale_action(fail_action)
            scale = np.where(merged["wf_path_quality_prior_pass"].to_numpy(dtype=bool), 1.0, fail_scale)
            base_scale = pd.to_numeric(merged.get("wf_position_scale", merged.get("position_scale", 1.0)), errors="coerce").fillna(1.0)
            merged["wf_position_scale"] = base_scale.to_numpy(dtype=float) * scale
            merged["position_scale"] = merged["wf_position_scale"]
        adjusted_parts.append(merged)
        fold_rows.append(
            {
                "wf_fold": fold["wf_fold"],
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "group_spec": group_spec,
                "metric": metric.name,
                "direction": metric.direction,
                "quantile": quantile,
                "fail_action": fail_action,
                "train_rows": int(len(train)),
                "train_groups": int(len(metrics)),
                "threshold": threshold,
                "test_orders_before": int(len(test)),
                "test_orders_after": int(len(merged)),
                "test_pass_orders": int(gate_pass.fillna(False).sum()),
            }
        )
    if adjusted_parts:
        adjusted = pd.concat(adjusted_parts, ignore_index=True)
    else:
        adjusted = selected.iloc[0:0].copy()
    if "wf_position_scale" not in adjusted.columns:
        adjusted = set_scale_columns(adjusted, 1.0)
    adjusted = adjusted.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    return adjusted, fold_rows


def parse_scale_action(action: str) -> float:
    if not action.startswith("scale_"):
        raise ValueError(f"Unsupported fail action: {action}")
    value = action.split("_", 1)[1].replace("p", ".")
    return float(value)


def set_scale_columns(frame: pd.DataFrame, scale: float) -> pd.DataFrame:
    out = frame.copy()
    base = pd.to_numeric(out.get("wf_position_scale", out.get("position_scale", 1.0)), errors="coerce").fillna(1.0)
    out["wf_position_scale"] = base * float(scale)
    out["position_scale"] = out["wf_position_scale"]
    return out


def build_scenarios(args: argparse.Namespace) -> list[FillScenario]:
    scenarios = [
        FillScenario(fill, 100.0, 1.0, exit_adv)
        for fill in parse_float_csv(args.stress_fill_through_cents)
        for exit_adv in parse_float_csv(args.stress_exit_adverse_cents)
    ]
    if args.include_partial_stress:
        for exit_adv in parse_float_csv(args.stress_exit_adverse_cents):
            scenarios.append(FillScenario(5.0, 0.1, 0.25, exit_adv))
    unique: dict[str, FillScenario] = {}
    for scenario in scenarios:
        unique[scenario.key] = scenario
    return list(unique.values())


def evaluate_candidate(
    *,
    candidate_id: str,
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    scenarios: list[FillScenario],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    replay_frame = trim_for_replay(orders)
    for scenario in scenarios:
        trades, fill_audit = replay_orders(replay_frame, sessions, args, scenario)
        metrics = summarize_scopes(trades, split_date, recent_start, float(args.initial_capital))
        row = {
            "candidate_id": candidate_id,
            "scenario_key": scenario.key,
            "fill_through_cents": scenario.fill_through_cents,
            "entry_participation_pct": scenario.entry_participation_pct,
            "min_fill_fraction": scenario.min_fill_fraction,
            "exit_adverse_cents": scenario.exit_adverse_cents,
            "source_orders": int(len(orders)),
            **fill_audit,
            **flatten_metrics(metrics),
        }
        row.update(pass_flags(row, args))
        if candidate_id == "baseline":
            row["delta_validation_net_vs_baseline"] = 0.0
            row["delta_validation_win_vs_baseline"] = 0.0
            row["delta_validation_trades_vs_baseline"] = 0
        rows.append(row)
    return rows


def trim_for_replay(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "session_date",
        "signal_time",
        "signal_index",
        "minute",
        "motif",
        "side",
        "variant",
        "base_key",
        "limit_price",
        "entry_timeout_bars",
        "wf_target_per_share",
        "wf_stop_per_share",
        "wf_max_hold_minutes",
        "wf_failure_exit_minutes",
        "wf_failure_min_favorable",
        "wf_lock_trigger",
        "wf_lock_profit",
        "wf_trail_start",
        "wf_trail_distance",
        "position_scale",
        "wf_position_scale",
        "wf_fold",
        "wf_path_quality_prior_gate",
        "wf_path_quality_prior_value",
        "wf_path_quality_prior_threshold",
        "wf_path_quality_prior_pass",
    ]
    keep = [column for column in columns if column in frame.columns]
    out = frame[keep].copy()
    if "wf_position_scale" not in out.columns:
        out["wf_position_scale"] = pd.to_numeric(out.get("position_scale", 1.0), errors="coerce").fillna(1.0)
    if "position_scale" not in out.columns:
        out["position_scale"] = out["wf_position_scale"]
    return out


def aggregate_candidate(
    candidate_id: str,
    rows: list[dict[str, Any]],
    baseline_by_scenario: dict[str, dict[str, Any]],
    orders: pd.DataFrame,
    fold_audit: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    validation_nets = [float(row["validation_total_net_pnl"]) for row in rows]
    validation_wins = [float(row["validation_win_rate"]) for row in rows]
    validation_trades = [int(row["validation_trades"]) for row in rows]
    recent_nets = [float(row["recent_total_net_pnl"]) for row in rows]
    all_nets = [float(row["all_total_net_pnl"]) for row in rows]
    all_wins = [float(row["all_win_rate"]) for row in rows]
    deltas = []
    for row in rows:
        baseline = baseline_by_scenario.get(str(row["scenario_key"]))
        if baseline is not None:
            deltas.append(float(row["validation_total_net_pnl"]) - float(baseline["validation_total_net_pnl"]))
    pass_count = sum(1 for row in rows if bool(row["manufacturing_pass"]))
    fold_pass = sum(int(item.get("test_pass_orders", 0)) for item in (fold_audit or []))
    fold_before = sum(int(item.get("test_orders_before", 0)) for item in (fold_audit or []))
    scaled_orders = int((pd.to_numeric(orders.get("wf_position_scale", 1.0), errors="coerce").fillna(1.0) < 0.999).sum())
    return {
        "candidate_id": candidate_id,
        "source_orders": int(len(orders)),
        "scaled_or_downsized_orders": scaled_orders,
        "path_gate_pass_rate": float(fold_pass / fold_before) if fold_before else 1.0,
        "scenario_passes": int(pass_count),
        "scenario_count": int(len(rows)),
        "all_stress_pass": int(pass_count) == int(len(rows)) and len(rows) > 0,
        "min_validation_trades": min(validation_trades) if validation_trades else 0,
        "min_validation_win_rate": min(validation_wins) if validation_wins else 0.0,
        "min_validation_net": min(validation_nets) if validation_nets else 0.0,
        "min_recent_net": min(recent_nets) if recent_nets else 0.0,
        "min_all_win_rate": min(all_wins) if all_wins else 0.0,
        "min_all_net": min(all_nets) if all_nets else 0.0,
        "worst_delta_validation_net_vs_baseline": min(deltas) if deltas else 0.0,
        "best_delta_validation_net_vs_baseline": max(deltas) if deltas else 0.0,
        "avg_delta_validation_net_vs_baseline": sum(deltas) / len(deltas) if deltas else 0.0,
    }


def candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["all_stress_pass"]),
        int(row["min_validation_trades"]) >= 50,
        float(row["min_validation_win_rate"]),
        float(row["min_validation_net"]),
        float(row["worst_delta_validation_net_vs_baseline"]),
        float(row["min_recent_net"]),
        float(row["min_all_win_rate"]),
    )


def scenario_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["manufacturing_pass"]),
        float(row["validation_total_net_pnl"]),
        float(row["validation_win_rate"]),
        float(row["recent_total_net_pnl"]),
    )


def safe_name(value: str) -> str:
    out = []
    for char in value:
        if char.isalnum() or char in {"-", "_", "."}:
            out.append(char)
        else:
            out.append("_")
    return "".join(out).strip("_")[:180] or "candidate"


def parse_str_csv(raw: str) -> list[str]:
    return [item.strip() for item in str(raw).split(",") if item.strip()]


def finite_float(value: Any, default: float = math.nan) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Action-Policy Path-Quality Prior Scan",
        "",
        "## Summary",
        "",
        f"- selected orders: `{summary['selected_orders']}`",
        f"- universe orders: `{summary['universe_orders']}`",
        f"- source selected orders: {summary['source_selected_orders']}",
        f"- universe rows: {summary['universe_rows']}",
        f"- scenarios: {', '.join(summary['scenarios'])}",
        f"- candidates: {summary['candidate_count']}",
        f"- all-stress pass candidates: {summary['all_stress_pass_candidates']}",
        f"- audit no future function: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "## Top Candidates",
        "",
    ]
    top = summary["top_candidates"][:15]
    if top:
        lines.append(
            "| rank | candidate | pass | orders | gate pass | min val trades | min val win | min val net | min recent net | worst val delta | min all win |"
        )
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top, start=1):
            lines.append(
                f"| {index} | `{row['candidate_id']}` | {row['all_stress_pass']} | {row['source_orders']} | "
                f"{row['path_gate_pass_rate']:.1%} | {row['min_validation_trades']} | "
                f"{row['min_validation_win_rate']:.1%} | ${row['min_validation_net']:,.2f} | "
                f"${row['min_recent_net']:,.2f} | ${row['worst_delta_validation_net_vs_baseline']:,.2f} | "
                f"{row['min_all_win_rate']:.1%} |"
            )
    else:
        lines.append("No candidates evaluated.")
    lines.extend(
        [
            "",
            "## Baseline Rows",
            "",
            "| scenario | val trades | val win | val net | recent net | pass |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["baseline_rows"]:
        lines.append(
            f"| `{row['scenario_key']}` | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"{row['manufacturing_pass']} |"
        )
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "For every test fold, path-quality priors are computed from the fold's train sessions only. "
            "The tested order's own future MFE, MAE, fill result, and exit result are never used as features. "
            "The scan can only drop or scale already-selected q0.45 limit orders; it cannot choose a new entry.",
            "",
            "## Files",
            "",
            f"- candidates: `{summary['outputs']['candidates_csv']}`",
            f"- scenarios: `{summary['outputs']['scenarios_csv']}`",
            f"- labeled universe sample: `{summary['outputs']['labeled_universe_sample']}`",
            f"- summary json: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
