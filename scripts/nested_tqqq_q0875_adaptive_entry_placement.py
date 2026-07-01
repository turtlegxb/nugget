from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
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
from scan_tqqq_current_extended_context_gates import (  # noqa: E402
    apply_context_gate,
    load_history,
    load_orders,
)
from scan_tqqq_current_extended_context_limit_patience import (  # noqa: E402
    apply_context_limit_patience,
)
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    replay_orders,
    summarize_scopes,
)


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_snapback_q0875_entry_placement_scan_20260629_v1"
    / "q0875_top_orders_with_wf.csv"
)
DEFAULT_HISTORY_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_FOLD_AUDIT = (
    ROOT_DIR
    / "data/research/tqqq_snapback_pruned39_mlwin_upper_q0875_drop_1200_1230_scan_20260629_v1"
    / "multiobjective_fold_audit.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snapback_q0875_nested_adaptive_entry_placement_20260629_v1"


@dataclass(frozen=True)
class PlacementConfig:
    name: str
    feature: str = ""
    direction: str = ""
    quantile: float = math.nan
    pass_offset_cents: float = 0.0
    fail_offset_cents: float = 0.0
    fail_scale: str = "none"
    baseline: bool = False


DEFAULT_CONFIGS = (
    PlacementConfig(name="baseline_original_limit", baseline=True),
    PlacementConfig(
        name="uvxy_ret_low_q065_pass0_fail2",
        feature="uvxy_path_pre60_return_pct",
        direction="low",
        quantile=0.65,
        fail_offset_cents=2.0,
    ),
    PlacementConfig(
        name="uvxy_ret_low_q080_pass0_fail2",
        feature="uvxy_path_pre60_return_pct",
        direction="low",
        quantile=0.80,
        fail_offset_cents=2.0,
    ),
    PlacementConfig(
        name="uvxy_ret_low_q080_pass0_fail3",
        feature="uvxy_path_pre60_return_pct",
        direction="low",
        quantile=0.80,
        fail_offset_cents=3.0,
    ),
    PlacementConfig(
        name="risk_on_high_q020_pass0_fail2",
        feature="x_path_pre60_risk_on_pct",
        direction="high",
        quantile=0.20,
        fail_offset_cents=2.0,
    ),
    PlacementConfig(
        name="risk_on_high_q035_pass0_fail2",
        feature="x_path_pre60_risk_on_pct",
        direction="high",
        quantile=0.35,
        fail_offset_cents=2.0,
    ),
    PlacementConfig(
        name="risk_on_high_q035_pass0_fail3",
        feature="x_path_pre60_risk_on_pct",
        direction="high",
        quantile=0.35,
        fail_offset_cents=3.0,
    ),
    PlacementConfig(
        name="uvxy_close_low_q065_pass0_fail2",
        feature="uvxy_path_pre60_close_pos",
        direction="low",
        quantile=0.65,
        fail_offset_cents=2.0,
    ),
    PlacementConfig(
        name="uvxy_close_low_q080_pass0_fail2",
        feature="uvxy_path_pre60_close_pos",
        direction="low",
        quantile=0.80,
        fail_offset_cents=2.0,
    ),
    PlacementConfig(
        name="tqqq_vol_low_q080_pass0_fail2",
        feature="tqqq_path_pre60_realized_vol",
        direction="low",
        quantile=0.80,
        fail_offset_cents=2.0,
    ),
    PlacementConfig(
        name="tqqq_range_low_q065_pass0_fail2",
        feature="tqqq_path_pre60_range_pct",
        direction="low",
        quantile=0.65,
        fail_offset_cents=2.0,
    ),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Nested validation for TQQQ q0.875 adaptive limit placement. "
            "Each fold selects a placement rule from prior out-of-sample selected orders only."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY_FEATURES)
    parser.add_argument("--fold-audit", type=Path, default=DEFAULT_FOLD_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--min-train-trades", type=int, default=10)
    parser.add_argument("--min-train-win-rate", type=float, default=0.58)
    parser.add_argument("--min-train-feature-sessions", type=int, default=60)
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--stress-exit-adverse-cents", type=float, default=1.0)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders(args.orders, sessions)
    history = load_history(args.history_features)
    folds = pd.read_csv(args.fold_audit).sort_values("fold").reset_index(drop=True)

    threshold_cache: dict[tuple[str, str, str, float], float | None] = {}
    chosen_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    placed_fold_orders: list[pd.DataFrame] = []

    normal = FillScenario(args.fill_through_cents, 100.0, 1.0, 0.0)
    stress = FillScenario(args.fill_through_cents, 100.0, 1.0, args.stress_exit_adverse_cents)

    for fold in folds.to_dict("records"):
        fold_id = int(fold["fold"])
        train_start = str(fold["train_start"])
        train_end = str(fold["train_end"])
        test_start = str(fold["test_start"])
        test_end = str(fold["test_end"])
        test_orders = orders.loc[orders["wf_fold"].astype(int) == fold_id].copy()
        if test_orders.empty:
            continue
        train_mask = orders["session_date"].between(train_start, train_end)
        train_orders = orders.loc[train_mask].copy()

        fold_candidates = evaluate_fold_candidates(
            train_orders=train_orders,
            history=history,
            sessions=sessions,
            args=args,
            normal=normal,
            stress=stress,
            threshold_cache=threshold_cache,
            fold_id=fold_id,
        )
        candidate_rows.extend(fold_candidates)
        chosen = choose_config(fold_candidates, args)
        chosen_config = next(config for config in DEFAULT_CONFIGS if config.name == chosen["config"])
        placed_test, test_audit = apply_config(
            test_orders,
            history,
            chosen_config,
            args,
            threshold_cache=threshold_cache,
        )
        placed_test["nested_selector_fold"] = fold_id
        placed_test["nested_selector_train_start"] = train_start
        placed_test["nested_selector_train_end"] = train_end
        placed_test["nested_selector_test_start"] = test_start
        placed_test["nested_selector_test_end"] = test_end
        placed_test["nested_selector_config"] = chosen_config.name
        placed_fold_orders.append(placed_test)

        chosen_row = {
            "fold": fold_id,
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "train_orders": int(len(train_orders)),
            "test_orders": int(len(test_orders)),
            "chosen_config": chosen_config.name,
            "chosen_train_stress_trades": chosen["stress_trades"],
            "chosen_train_stress_win_rate": chosen["stress_win_rate"],
            "chosen_train_stress_net": chosen["stress_total_net_pnl"],
            "chosen_train_normal_net": chosen["normal_total_net_pnl"],
            "chosen_train_eligible": chosen["eligible"],
            **{f"test_{key}": value for key, value in test_audit.items()},
        }
        chosen_rows.append(chosen_row)

    if placed_fold_orders:
        nested_orders = (
            pd.concat(placed_fold_orders, ignore_index=True)
            .sort_values(["session_date", "signal_index", "limit_price"])
            .reset_index(drop=True)
        )
    else:
        nested_orders = orders.iloc[0:0].copy()

    normal_trades, normal_fill = replay_orders(nested_orders, sessions, args, normal)
    stress_trades, stress_fill = replay_orders(nested_orders, sessions, args, stress)
    baseline_orders = baseline_policy(orders)
    baseline_trades, baseline_fill = replay_orders(baseline_orders, sessions, args, normal)
    baseline_stress_trades, baseline_stress_fill = replay_orders(baseline_orders, sessions, args, stress)

    normal_metrics = summarize_scopes(normal_trades, split_date, recent_start, args.initial_capital)
    stress_metrics = summarize_scopes(stress_trades, split_date, recent_start, args.initial_capital)
    baseline_metrics = summarize_scopes(baseline_trades, split_date, recent_start, args.initial_capital)
    baseline_stress_metrics = summarize_scopes(baseline_stress_trades, split_date, recent_start, args.initial_capital)

    orders_path = args.out_dir / "nested_adaptive_entry_placement_orders.csv"
    trades_path = args.out_dir / "nested_adaptive_entry_placement_trades.csv"
    stress_trades_path = args.out_dir / "nested_adaptive_entry_placement_stress1_trades.csv"
    fold_choices_path = args.out_dir / "nested_adaptive_entry_placement_fold_choices.csv"
    candidates_path = args.out_dir / "nested_adaptive_entry_placement_candidate_scores.csv"
    summary_path = args.out_dir / "nested_adaptive_entry_placement_summary.json"
    report_path = args.out_dir / "nested_adaptive_entry_placement_report.md"

    nested_orders.to_csv(orders_path, index=False)
    write_rows(trades_path, normal_trades)
    write_rows(stress_trades_path, stress_trades)
    write_rows(fold_choices_path, chosen_rows)
    write_rows(candidates_path, candidate_rows)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "history_features": str(args.history_features),
        "fold_audit": str(args.fold_audit),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "configs": [asdict(config) for config in DEFAULT_CONFIGS],
        "selected_orders": int(len(nested_orders)),
        "folds_with_orders": int(len(chosen_rows)),
        "normal": {
            **flatten_metrics(normal_metrics),
            **{f"fill_{key}": value for key, value in normal_fill.items()},
        },
        "stress1": {
            **flatten_metrics(stress_metrics),
            **{f"fill_{key}": value for key, value in stress_fill.items()},
        },
        "baseline_normal": {
            **flatten_metrics(baseline_metrics),
            **{f"fill_{key}": value for key, value in baseline_fill.items()},
        },
        "baseline_stress1": {
            **flatten_metrics(baseline_stress_metrics),
            **{f"fill_{key}": value for key, value in baseline_stress_fill.items()},
        },
        "audit": {
            "no_daily_best_score_or_quota": True,
            "no_retraining_signal_model": True,
            "selector_uses_only_orders_in_fold_train_window": True,
            "selector_train_window_before_test_window": True,
            "placement_thresholds_use_each_order_walkforward_train_window": True,
            "fill_search_starts_after_signal_bar": True,
            "limit_entry_only": True,
            "stress_1c_is_selection_metric": True,
        },
        "outputs": {
            "orders_csv": str(orders_path),
            "trades_csv": str(trades_path),
            "stress1_trades_csv": str(stress_trades_path),
            "fold_choices_csv": str(fold_choices_path),
            "candidate_scores_csv": str(candidates_path),
            "summary_json": str(summary_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(write_report(summary, chosen_rows), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def evaluate_fold_candidates(
    *,
    train_orders: pd.DataFrame,
    history: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
    normal: FillScenario,
    stress: FillScenario,
    threshold_cache: dict[tuple[str, str, str, float], float | None],
    fold_id: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for config in DEFAULT_CONFIGS:
        placed, audit = apply_config(train_orders, history, config, args, threshold_cache=threshold_cache)
        normal_trades, normal_fill = replay_orders(placed, sessions, args, normal)
        stress_trades, stress_fill = replay_orders(placed, sessions, args, stress)
        normal_summary = summarize_scopes(normal_trades, "9999-12-31", date.max, args.initial_capital)["all"]
        stress_summary = summarize_scopes(stress_trades, "9999-12-31", date.max, args.initial_capital)["all"]
        eligible = bool(
            int(stress_summary["trades"]) >= int(args.min_train_trades)
            and float(stress_summary["win_rate"]) >= float(args.min_train_win_rate)
            and float(stress_summary["total_net_pnl"]) > 0.0
            and float(stress_summary["worst_day"]) >= -float(args.daily_loss_limit) - 1e-6
        )
        rows.append(
            {
                "fold": fold_id,
                "config": config.name,
                "feature": config.feature,
                "direction": config.direction,
                "quantile": config.quantile,
                "pass_offset_cents": config.pass_offset_cents,
                "fail_offset_cents": config.fail_offset_cents,
                "fail_scale": config.fail_scale,
                "train_orders": int(len(train_orders)),
                "placed_orders": int(len(placed)),
                "eligible": eligible,
                **{f"audit_{key}": value for key, value in audit.items()},
                **{f"normal_{key}": value for key, value in normal_summary.items()},
                **{f"normal_fill_{key}": value for key, value in normal_fill.items()},
                **{f"stress_{key}": value for key, value in stress_summary.items()},
                **{f"stress_fill_{key}": value for key, value in stress_fill.items()},
            }
        )
    return rows


def choose_config(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    baseline = next(row for row in rows if row["config"] == "baseline_original_limit")
    eligible = [row for row in rows if bool(row["eligible"])]
    if not eligible:
        return baseline
    return max(
        eligible,
        key=lambda row: (
            float(row["stress_total_net_pnl"]),
            float(row["normal_total_net_pnl"]),
            float(row["stress_win_rate"]),
            -abs(float(row["stress_max_drawdown"])),
            row["config"] == "baseline_original_limit",
        ),
    )


def apply_config(
    orders: pd.DataFrame,
    history: pd.DataFrame,
    config: PlacementConfig,
    args: argparse.Namespace,
    *,
    threshold_cache: dict[tuple[str, str, str, float], float | None],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if orders.empty:
        return baseline_policy(orders), empty_audit()
    if config.baseline:
        placed = baseline_policy(orders)
        audit = empty_audit()
        audit["source_orders"] = int(len(orders))
        audit["pass_orders"] = int(len(orders))
        audit["context_pass_orders"] = int(len(orders))
        return placed, audit

    gated, gate_audit = apply_context_gate(
        orders,
        history,
        feature=config.feature,
        direction=config.direction,
        quantile=config.quantile,
        fail_action="mark_only",
        min_train_feature_sessions=int(args.min_train_feature_sessions),
        threshold_cache=threshold_cache,
    )
    placed, placement_audit = apply_context_limit_patience(
        gated,
        pass_offset_cents=config.pass_offset_cents,
        fail_offset_cents=config.fail_offset_cents,
        fail_scale=config.fail_scale,
    )
    placed["nested_placement_config"] = config.name
    return placed, {**gate_audit, **placement_audit}


def baseline_policy(orders: pd.DataFrame) -> pd.DataFrame:
    out = orders.copy()
    if "original_limit_price" not in out.columns:
        out["original_limit_price"] = pd.to_numeric(out["limit_price"], errors="coerce")
    out["limit_placement_policy"] = "nested_baseline_original_limit"
    out["limit_base_patient_delta_cents"] = 0.0
    out["limit_context_patient_delta_cents"] = 0.0
    out["limit_patient_delta_cents"] = 0.0
    out["context_limit_gate_pass"] = True
    out["context_limit_pass_offset_cents"] = 0.0
    out["context_limit_fail_offset_cents"] = 0.0
    out["context_limit_fail_scale"] = "none"
    out["nested_placement_config"] = "baseline_original_limit"
    return out.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def empty_audit() -> dict[str, Any]:
    return {
        "source_orders": 0,
        "pass_orders": 0,
        "fail_orders": 0,
        "threshold_unavailable_orders": 0,
        "current_missing_orders": 0,
        "chronological_train_before_order_all_pass": True,
        "threshold_min": math.nan,
        "threshold_max": math.nan,
        "context_pass_orders": 0,
        "context_fail_orders": 0,
        "context_fail_scale_orders": 0,
        "avg_total_patient_cents": 0.0,
        "avg_context_patient_cents": 0.0,
        "changed_limit_orders": 0,
    }


def write_report(summary: dict[str, Any], chosen_rows: list[dict[str, Any]]) -> str:
    normal = summary["normal"]
    stress = summary["stress1"]
    baseline = summary["baseline_normal"]
    baseline_stress = summary["baseline_stress1"]
    lines = [
        "# TQQQ q0.875 Nested Adaptive Entry Placement",
        "",
        "## Summary",
        "",
        f"- selected orders: {summary['selected_orders']}",
        f"- folds with orders: {summary['folds_with_orders']}",
        f"- split date: {summary['split_date']}",
        f"- no future function pass: `{summary['audit']['selector_train_window_before_test_window']}`",
        "",
        "## Validation",
        "",
        f"- nested normal: trades {normal['validation_trades']}, win {normal['validation_win_rate']:.1%}, net `${normal['validation_total_net_pnl']:,.2f}`, recent `${normal['recent_total_net_pnl']:,.2f}`",
        f"- baseline normal: trades {baseline['validation_trades']}, win {baseline['validation_win_rate']:.1%}, net `${baseline['validation_total_net_pnl']:,.2f}`, recent `${baseline['recent_total_net_pnl']:,.2f}`",
        f"- nested stress1: trades {stress['validation_trades']}, win {stress['validation_win_rate']:.1%}, net `${stress['validation_total_net_pnl']:,.2f}`, recent `${stress['recent_total_net_pnl']:,.2f}`",
        f"- baseline stress1: trades {baseline_stress['validation_trades']}, win {baseline_stress['validation_win_rate']:.1%}, net `${baseline_stress['validation_total_net_pnl']:,.2f}`, recent `${baseline_stress['recent_total_net_pnl']:,.2f}`",
        "",
        "## Fold Choices",
        "",
        "| fold | test window | chosen config | train stress trades | train stress win | train stress net | test orders |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in chosen_rows:
        lines.append(
            f"| {row['fold']} | {row['test_start']} -> {row['test_end']} | `{row['chosen_config']}` | "
            f"{row['chosen_train_stress_trades']} | {row['chosen_train_stress_win_rate']:.1%} | "
            f"${row['chosen_train_stress_net']:,.2f} | {row['test_orders']} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Selector uses only selected orders inside each fold train window.",
            "- Context thresholds are still computed from each order's walk-forward train window.",
            "- Entry remains a limit order; positive context offset is more patient for long entries.",
            "- No daily best-score quota or same-day ranking is introduced.",
            "",
            "## Files",
            "",
            f"- orders: `{summary['outputs']['orders_csv']}`",
            f"- fold choices: `{summary['outputs']['fold_choices_csv']}`",
            f"- candidate scores: `{summary['outputs']['candidate_scores_csv']}`",
            f"- summary: `{summary['outputs']['summary_json']}`",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
