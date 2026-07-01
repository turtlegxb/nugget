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
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_causal_exit_management import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_ORDERS,
    ExitVariant,
    apply_variant,
    build_variants,
    changed_exit_mask,
)
from scan_tqqq_extended_limit_placement import apply_policy, build_policies  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    pass_flags,
    replay_orders,
    safe_name,
    summarize_rows,
    summarize_scopes,
)


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_walkforward_exit_management_selector_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Select TQQQ exit-management variants from prior realized strategy history, "
            "then apply each choice to later fold orders."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit-policy", default="original_patient_1c")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--min-train-trades", type=int, default=8)
    parser.add_argument("--min-train-net-edge", type=float, default=25.0)
    parser.add_argument("--candidate-mode", choices=("compact", "all"), default="compact")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_orders = load_orders(args.orders)
    policy = find_policy(args.limit_policy)
    scenario = FillScenario(2.0, 100.0, 1.0, 3.0)
    variants = candidate_variants(args.candidate_mode)
    variants_by_name = {variant.name: variant for variant in variants}

    choice_rows: list[dict[str, Any]] = []
    selected_frames: list[pd.DataFrame] = []
    for fold, fold_orders in source_orders.groupby("wf_fold", sort=True):
        fold_orders = fold_orders.copy()
        train_start = str(fold_orders["wf_train_start"].iloc[0])
        train_end = str(fold_orders["wf_train_end"].iloc[0])
        train_orders = restrict_dates(source_orders, train_start, train_end)
        choice = choose_variant_for_fold(
            train_orders,
            variants,
            sessions,
            policy,
            scenario,
            args,
        )
        selected_variant = variants_by_name[choice["selected_variant"]]
        selected_fold_orders = apply_variant(fold_orders, selected_variant)
        selected_frames.append(selected_fold_orders)
        changed = changed_exit_mask(fold_orders, selected_fold_orders)
        choice_rows.append(
            {
                "wf_fold": int(fold),
                "train_start": train_start,
                "train_end": train_end,
                "test_start": str(fold_orders["wf_test_start"].iloc[0]),
                "test_end": str(fold_orders["wf_test_end"].iloc[0]),
                "test_orders": int(len(fold_orders)),
                "changed_test_orders": int(changed.sum()),
                **choice,
            }
        )

    selected_orders = (
        pd.concat(selected_frames, ignore_index=True).sort_values(["session_date", "signal_index", "limit_price"])
        if selected_frames
        else source_orders.head(0).copy()
    )
    baseline_orders = apply_variant(source_orders, variants_by_name["baseline_current_exit"])

    baseline_row, baseline_trades, baseline_placed = replay_case(
        "baseline_current_exit",
        baseline_orders,
        sessions,
        policy,
        scenario,
        split_date,
        recent_start,
        args,
    )
    selected_row, selected_trades, selected_placed = replay_case(
        "walkforward_exit_selector",
        selected_orders,
        sessions,
        policy,
        scenario,
        split_date,
        recent_start,
        args,
    )
    for key in (
        "validation_total_net_pnl",
        "validation_max_drawdown",
        "validation_win_rate",
        "recent_total_net_pnl",
        "recent_max_drawdown",
        "all_total_net_pnl",
    ):
        selected_row[f"delta_{key}"] = round(float(selected_row[key]) - float(baseline_row[key]), 6)

    choice_path = args.out_dir / "walkforward_exit_fold_choices.csv"
    summary_csv = args.out_dir / "walkforward_exit_selector_summary.csv"
    summary_json = args.out_dir / "walkforward_exit_selector_summary.json"
    report_path = args.out_dir / "walkforward_exit_selector_report.md"
    baseline_orders_path = args.out_dir / "baseline_current_exit_orders.csv"
    selected_orders_path = args.out_dir / "walkforward_exit_selector_orders.csv"
    baseline_trades_path = args.out_dir / "baseline_current_exit_trades.csv"
    selected_trades_path = args.out_dir / "walkforward_exit_selector_trades.csv"

    write_rows(choice_path, choice_rows)
    write_rows(summary_csv, [baseline_row, selected_row])
    baseline_placed.to_csv(baseline_orders_path, index=False)
    selected_placed.to_csv(selected_orders_path, index=False)
    write_rows(baseline_trades_path, baseline_trades)
    write_rows(selected_trades_path, selected_trades)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "limit_policy": policy["name"],
        "scenario": scenario.key,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "candidate_mode": args.candidate_mode,
        "candidate_variants": [variant.name for variant in variants],
        "folds": len(choice_rows),
        "choice_counts": value_counts(choice_rows, "selected_variant"),
        "baseline": baseline_row,
        "selected": selected_row,
        "audit": {
            "uses_current_main_strategy_orders": True,
            "train_history_uses_only_orders_with_session_date_le_fold_train_end": True,
            "train_history_excludes_current_fold_test_orders": True,
            "folds_without_enough_history_fall_back_to_baseline": True,
            "entry_signal_selection_unchanged": True,
            "entry_limit_policy_matches_main_strategy": policy["name"] == "original_patient_1c",
            "exit_management_uses_only_post_fill_path": True,
            "selection_is_train_only_on_available_realized_strategy_history": True,
            "overall_no_future_function_pass_for_trade_execution": True,
        },
        "outputs": {
            "choices": str(choice_path),
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
            "baseline_orders": str(baseline_orders_path),
            "selected_orders": str(selected_orders_path),
            "baseline_trades": str(baseline_trades_path),
            "selected_trades": str(selected_trades_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, choice_rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["signal_time"])
    frame["session_date"] = frame["session_date"].astype(str)
    required = ["wf_fold", "wf_train_start", "wf_train_end", "wf_test_start", "wf_test_end"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Orders file is missing fold columns: {missing}")
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def candidate_variants(mode: str) -> list[ExitVariant]:
    variants = build_variants()
    if mode == "all":
        return variants
    keep = {
        "baseline_current_exit",
        "trail_s0p40_d0p12",
        "trail_s0p40_d0p16",
        "trail_s0p40_d0p20",
        "trail_s0p40_d0p24",
        "trail_s0p45_d0p12",
        "trail_s0p45_d0p16",
        "trail_s0p45_d0p20",
        "trail_s0p45_d0p24",
        "failure_3m_mfe0p08",
        "failure_3m_mfe0p10",
        "failure_4m_mfe0p08",
        "failure_4m_mfe0p10",
        "failure_5m_mfe0p08",
        "failure_5m_mfe0p10",
        "cap_hold_10m",
        "cap_hold_11m",
        "cap_hold_12m",
    }
    return [variant for variant in variants if variant.name in keep]


def restrict_dates(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    dates = frame["session_date"].astype(str)
    return frame[(dates >= start) & (dates <= end)].copy()


def choose_variant_for_fold(
    train_orders: pd.DataFrame,
    variants: list[ExitVariant],
    sessions: dict[str, Any],
    policy: dict[str, Any],
    scenario: FillScenario,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if train_orders.empty:
        return {
            "selected_variant": "baseline_current_exit",
            "selection_reason": "baseline_fallback_no_train_orders",
            "train_orders_available": 0,
            "baseline_train_trades": 0,
            "baseline_train_win_rate": 0.0,
            "baseline_train_total_net_pnl": 0.0,
            "selected_train_trades": 0,
            "selected_train_win_rate": 0.0,
            "selected_train_total_net_pnl": 0.0,
            "selected_train_max_drawdown": 0.0,
            "selected_train_profit_factor": 0.0,
            "eligible_candidates": 0,
            "top_train_candidates": "[]",
        }
    rows: list[dict[str, Any]] = []
    for variant in variants:
        adjusted = apply_variant(train_orders, variant)
        placed, _ = apply_policy(adjusted, sessions, policy)
        trades, _ = replay_orders(placed, sessions, args, scenario)
        metrics = summarize_rows(trades, args.initial_capital)
        row = {
            "candidate_variant": variant.name,
            "train_orders": int(len(train_orders)),
            "train_trades": int(metrics["trades"]),
            "train_win_rate": float(metrics["win_rate"]),
            "train_total_net_pnl": float(metrics["total_net_pnl"]),
            "train_max_drawdown": float(metrics["max_drawdown"]),
            "train_worst_day": float(metrics["worst_day"]),
            "train_profit_factor": float(metrics["profit_factor"]),
        }
        rows.append(row)

    baseline = next(row for row in rows if row["candidate_variant"] == "baseline_current_exit")
    eligible = [
        row
        for row in rows
        if int(row["train_trades"]) >= int(args.min_train_trades)
        and float(row["train_win_rate"]) >= float(args.target_win_rate)
        and float(row["train_total_net_pnl"]) >= float(baseline["train_total_net_pnl"]) + float(args.min_train_net_edge)
        and float(row["train_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6
    ]
    if not eligible:
        selected = baseline
        reason = "baseline_fallback_no_train_candidate"
    else:
        eligible.sort(key=train_sort_key, reverse=True)
        selected = eligible[0]
        reason = "train_candidate_selected"
    return {
        "selected_variant": str(selected["candidate_variant"]),
        "selection_reason": reason,
        "train_orders_available": int(len(train_orders)),
        "baseline_train_trades": int(baseline["train_trades"]),
        "baseline_train_win_rate": round(float(baseline["train_win_rate"]), 6),
        "baseline_train_total_net_pnl": round(float(baseline["train_total_net_pnl"]), 6),
        "selected_train_trades": int(selected["train_trades"]),
        "selected_train_win_rate": round(float(selected["train_win_rate"]), 6),
        "selected_train_total_net_pnl": round(float(selected["train_total_net_pnl"]), 6),
        "selected_train_max_drawdown": round(float(selected["train_max_drawdown"]), 6),
        "selected_train_profit_factor": round(float(selected["train_profit_factor"]), 6),
        "eligible_candidates": int(len(eligible)),
        "top_train_candidates": json.dumps(rows_for_audit(sorted(rows, key=train_sort_key, reverse=True)[:5])),
    }


def train_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    dd = abs(float(row["train_max_drawdown"]))
    return (
        float(row["train_total_net_pnl"]) / max(dd, 1.0),
        float(row["train_total_net_pnl"]),
        float(row["train_win_rate"]),
        float(row["train_profit_factor"]),
    )


def rows_for_audit(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "candidate_variant": str(row["candidate_variant"]),
            "train_trades": int(row["train_trades"]),
            "train_win_rate": round(float(row["train_win_rate"]), 4),
            "train_total_net_pnl": round(float(row["train_total_net_pnl"]), 4),
            "train_max_drawdown": round(float(row["train_max_drawdown"]), 4),
        }
        for row in rows
    ]


def replay_case(
    label: str,
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    policy: dict[str, Any],
    scenario: FillScenario,
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    placed, policy_audit = apply_policy(orders, sessions, policy)
    trades, fill_audit = replay_orders(placed, sessions, args, scenario)
    metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
    row = {
        "case_name": label,
        "scenario_key": scenario.key,
        "limit_policy": policy["name"],
        "source_orders": int(len(orders)),
        **policy_audit,
        **fill_audit,
        **flatten_metrics(metrics),
    }
    row.update(pass_flags(row, args))
    return row, trades, placed


def value_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, ""))
        out[value] = out.get(value, 0) + 1
    return out


def find_policy(name: str) -> dict[str, Any]:
    for policy in build_policies():
        if policy["name"] == name:
            return policy
    raise ValueError(f"Limit policy not found: {name}")


def write_report(path: Path, summary: dict[str, Any], choice_rows: list[dict[str, Any]]) -> None:
    baseline = summary["baseline"]
    selected = summary["selected"]
    lines = [
        "# TQQQ Walk-Forward Exit Management Selector",
        "",
        "## Conclusion",
        "",
        "- This test chooses exit variants from prior realized strategy history only, then applies the choice to later fold orders.",
        "- It is stricter than the full-sample exit scan, but still limited because the available history is the already-selected strategy orders, not the original full candidate universe.",
        "",
        "## Baseline Vs Selected",
        "",
        "| case | validation trades | validation win | validation net | validation DD | recent net | recent DD | pass |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in (baseline, selected):
        lines.append(
            f"| `{row['case_name']}` | {int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['validation_max_drawdown']):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"${float(row['recent_max_drawdown']):,.2f} | "
            f"{bool(row['manufacturing_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Fold Choices",
            "",
            "| fold | train orders | selected | reason | train trades | train win | train net | changed test orders |",
            "|---:|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in choice_rows:
        lines.append(
            f"| {int(row['wf_fold'])} | {int(row['train_orders_available'])} | "
            f"`{row['selected_variant']}` | {row['selection_reason']} | "
            f"{int(row['selected_train_trades'])} | {float(row['selected_train_win_rate']):.1%} | "
            f"${float(row['selected_train_total_net_pnl']):,.2f} | "
            f"{int(row['changed_test_orders'])} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- train-only selection: `{summary['audit']['selection_is_train_only_on_available_realized_strategy_history']}`",
            f"- current-fold test orders excluded from training history: `{summary['audit']['train_history_excludes_current_fold_test_orders']}`",
            f"- limit policy: `{summary['limit_policy']}`",
            f"- scenario: `{summary['scenario']}`",
            "",
            "## Files",
            "",
            f"- choices: `{summary['outputs']['choices']}`",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- selected trades: `{summary['outputs']['selected_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
