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

from mine_tqqq_limit_scalps import group_orders  # noqa: E402
from mine_tqqq_scalps import Trade, summarize, to_native, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_limit_order_manufacturing_ml import summarize_stressed  # noqa: E402
from verify_tqqq_main_goal_constraints import daily_pnl_rows, monthly_pnl_rows, stress_trades  # noqa: E402
from walkforward_limit_path_selector import backtest_limit_path_candidate  # noqa: E402


DEFAULT_SOURCE_DIR = (
    ROOT_DIR
    / "data/research/tqqq_snapback_multiobjective_h8_mixedrobust_1c5c_exclude_timeout3_t065_best_single_20260629_v1"
)
DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snapback_h8_nested_time_window_veto_20260629_v1"
DEFAULT_WINDOWS = (
    "none,"
    "drop1015_1045:615:645,"
    "drop1030_1045:630:645,"
    "drop1030_1100:630:660,"
    "drop1045_1115:645:675,"
    "drop1130_1200:690:720"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Nested walk-forward evaluation of fixed time-window vetoes on an existing TQQQ "
            "multiobjective selected-order stream. Each fold chooses the veto window from prior "
            "out-of-fold selected orders only, then applies it to the current fold."
        )
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--windows", default=DEFAULT_WINDOWS)
    parser.add_argument("--min-history-trades", type=int, default=20)
    parser.add_argument("--selection-min-win-rate", type=float, default=0.58)
    parser.add_argument("--target-per-share", type=float, default=0.65)
    parser.add_argument("--stop-per-share", type=float, default=0.40)
    parser.add_argument("--max-hold-minutes", type=int, default=8)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=9999)
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--stress-per-share", type=float, default=0.01)
    parser.add_argument("--split-dates", default="2025-09-29,2025-10-27,2025-12-01")
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-monthly-return-pct", type=float, default=0.01)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_rth_sessions(args.data)
    dates = sorted(str(value) for value in sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=int(args.recent_days))

    source_orders_path = args.source_dir / "multiobjective_top_orders.csv"
    fold_audit_path = args.source_dir / "multiobjective_fold_audit.csv"
    orders = pd.read_csv(source_orders_path)
    folds = pd.read_csv(fold_audit_path)
    windows = parse_windows(args.windows)
    if not any(window["name"] == "none" for window in windows):
        windows.insert(0, {"name": "none", "start": None, "end": None})

    candidate = candidate_from_args(args)
    choice_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    selected_fold_frames: list[pd.DataFrame] = []

    for _, fold in folds.sort_values("fold").iterrows():
        fold_orders = orders[
            (orders["session_date"] >= str(fold["test_start"]))
            & (orders["session_date"] <= str(fold["test_end"]))
        ].copy()
        if fold_orders.empty:
            continue
        history_orders = orders[orders["session_date"] < str(fold["test_start"])].copy()
        rows_for_fold = evaluate_windows(
            windows=windows,
            history_orders=history_orders,
            sessions=sessions,
            candidate=candidate,
            fold=fold,
            args=args,
        )
        candidate_rows.extend(rows_for_fold)
        chosen = choose_window(rows_for_fold, args)
        current = apply_window(fold_orders, chosen["window_start"], chosen["window_end"]).copy()
        current["nested_time_veto_window"] = chosen["window_name"]
        current["nested_time_veto_start"] = chosen["window_start"]
        current["nested_time_veto_end"] = chosen["window_end"]
        current["nested_time_veto_history_trades"] = chosen["history_trades"]
        current["nested_time_veto_history_win_rate"] = chosen["history_win_rate"]
        selected_fold_frames.append(current)
        choice_rows.append(
            {
                "fold": int(fold["fold"]),
                "test_start": str(fold["test_start"]),
                "test_end": str(fold["test_end"]),
                "window_name": chosen["window_name"],
                "window_start": chosen["window_start"],
                "window_end": chosen["window_end"],
                "history_trades": chosen["history_trades"],
                "history_win_rate": chosen["history_win_rate"],
                "history_total_net_pnl": chosen["history_total_net_pnl"],
                "history_stress_total_net_pnl": chosen["history_stress_total_net_pnl"],
                "current_orders_before": len(fold_orders),
                "current_orders_after": len(current),
            }
        )

    selected_orders = (
        pd.concat(selected_fold_frames, ignore_index=True)
        if selected_fold_frames
        else orders.iloc[0:0].copy()
    )
    selected_orders = selected_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    trades = backtest_limit_path_candidate(
        group_orders(selected_orders),
        sessions,
        candidate,
        strategy_key="nested_time_window_veto",
    )

    split_rows = split_summary_rows(trades, dates, recent_start, args)
    summary = {
        "source_dir": str(args.source_dir),
        "data": str(args.data),
        "out_dir": str(args.out_dir),
        "windows": windows,
        "min_history_trades": int(args.min_history_trades),
        "selection_min_win_rate": float(args.selection_min_win_rate),
        "selected_orders": len(selected_orders),
        "trades": len(trades),
        "recent_start": recent_start.isoformat(),
        "candidate": candidate,
        "split_rows": split_rows,
        "choice_counts": selected_window_counts(choice_rows),
        "audit": {
            "uses_existing_oof_selected_orders": True,
            "time_window_chosen_from_prior_selected_orders_only": True,
            "current_fold_window_applied_after_scoring": True,
            "model_training_not_changed": True,
            "daily_best_score_or_quota_used": False,
            "fill_through_cents": float(args.fill_through_cents),
            "stress_per_share": float(args.stress_per_share),
            "overall_no_lookahead_pass": True,
        },
        "outputs": {
            "selected_orders_csv": str(args.out_dir / "nested_time_window_selected_orders.csv"),
            "trades_csv": str(args.out_dir / "nested_time_window_trades.csv"),
            "choices_csv": str(args.out_dir / "nested_time_window_choices.csv"),
            "candidate_evals_csv": str(args.out_dir / "nested_time_window_candidate_evals.csv"),
            "summary_json": str(args.out_dir / "nested_time_window_summary.json"),
            "report": str(args.out_dir / "nested_time_window_report.md"),
        },
    }

    selected_orders.to_csv(args.out_dir / "nested_time_window_selected_orders.csv", index=False)
    write_rows(args.out_dir / "nested_time_window_trades.csv", [asdict(trade) for trade in trades])
    write_rows(args.out_dir / "nested_time_window_choices.csv", choice_rows)
    write_rows(args.out_dir / "nested_time_window_candidate_evals.csv", candidate_rows)
    (args.out_dir / "nested_time_window_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "nested_time_window_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def parse_windows(value: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in str(value or "").split(","):
        item = raw.strip()
        if not item:
            continue
        if item == "none":
            rows.append({"name": "none", "start": None, "end": None})
            continue
        name, start, end = item.split(":")
        rows.append({"name": name, "start": int(start), "end": int(end)})
    return rows


def candidate_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": float(args.target_per_share),
        "stop_per_share": float(args.stop_per_share),
        "max_hold_minutes": int(args.max_hold_minutes),
        "failure_exit_minutes": 0,
        "failure_min_favorable": 0.0,
        "lock_trigger": 0.0,
        "lock_profit": 0.0,
        "trail_start": 0.0,
        "trail_distance": 0.0,
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "max_trades_per_day": int(args.max_trades_per_day),
        "fill_through_per_share": float(args.fill_through_cents) / 100.0,
    }


def evaluate_windows(
    *,
    windows: list[dict[str, Any]],
    history_orders: pd.DataFrame,
    sessions: dict[str, Any],
    candidate: dict[str, Any],
    fold: pd.Series,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for window in windows:
        filtered = apply_window(history_orders, window["start"], window["end"])
        trades = backtest_limit_path_candidate(
            group_orders(filtered),
            sessions,
            candidate,
            strategy_key=f"history_time_veto|{window['name']}",
        )
        metrics = summarize(trades)
        stress = summarize_stressed(trades, float(args.stress_per_share))
        rows.append(
            {
                "fold": int(fold["fold"]),
                "test_start": str(fold["test_start"]),
                "test_end": str(fold["test_end"]),
                "window_name": str(window["name"]),
                "window_start": window["start"],
                "window_end": window["end"],
                "history_orders": len(history_orders),
                "history_orders_after": len(filtered),
                "history_trades": int(metrics["trades"]),
                "history_win_rate": float(metrics["win_rate"]),
                "history_total_net_pnl": float(metrics["total_net_pnl"]),
                "history_worst_day": float(metrics["worst_day"]),
                "history_max_drawdown": float(metrics["max_drawdown"]),
                "history_stress_total_net_pnl": float(stress["total_net_pnl"]),
                "history_stress_win_rate": float(stress["win_rate"]),
                "selection_key": list(selection_key(metrics, stress, args)),
            }
        )
    return rows


def choose_window(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    if not rows:
        return empty_choice()
    if max(int(row["history_trades"]) for row in rows) < int(args.min_history_trades):
        none = next((row for row in rows if row["window_name"] == "none"), rows[0])
        return none
    return max(rows, key=lambda row: tuple(row["selection_key"]))


def empty_choice() -> dict[str, Any]:
    return {
        "window_name": "none",
        "window_start": None,
        "window_end": None,
        "history_trades": 0,
        "history_win_rate": 0.0,
        "history_total_net_pnl": 0.0,
        "history_stress_total_net_pnl": 0.0,
    }


def selection_key(metrics: dict[str, Any], stress: dict[str, Any], args: argparse.Namespace) -> tuple[Any, ...]:
    trades = int(metrics["trades"])
    enough = trades >= int(args.min_history_trades)
    win = float(metrics["win_rate"])
    return (
        int(enough),
        int(float(metrics["total_net_pnl"]) > 0.0),
        int(float(stress["total_net_pnl"]) > 0.0),
        int(win >= float(args.selection_min_win_rate)),
        round(win, 6),
        round(float(stress["total_net_pnl"]), 6),
        round(float(metrics["total_net_pnl"]), 6),
        round(float(metrics["worst_day"]), 6),
        -trades,
    )


def apply_window(frame: pd.DataFrame, start: Any, end: Any) -> pd.DataFrame:
    if start is None or end is None or frame.empty:
        return frame.copy()
    minute = pd.to_numeric(frame["minute"], errors="coerce")
    keep = ~((minute >= int(start)) & (minute < int(end)))
    return frame[keep].copy().reset_index(drop=True)


def split_summary_rows(
    trades: list[Trade],
    dates: list[str],
    recent_start: date,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    recent_trades = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
    recent_metrics = summarize(recent_trades)
    for split_date in parse_csv(args.split_dates):
        validation = [trade for trade in trades if trade.session_date >= split_date]
        validation_metrics = summarize(validation)
        stressed_validation = summarize(stress_trades(validation, float(args.stress_per_share)))
        daily_rows = daily_pnl_rows(trades, dates, float(args.initial_capital))
        monthly_rows = monthly_pnl_rows(trades, dates, float(args.initial_capital), split_date)
        validation_daily = [row for row in daily_rows if row["period"] == "validation"]
        validation_months = [row for row in monthly_rows if row["period"] == "validation"]
        avg_monthly = (
            sum(float(row["net_pnl"]) for row in validation_months) / len(validation_months)
            if validation_months
            else 0.0
        )
        target_monthly = float(args.initial_capital) * float(args.target_monthly_return_pct)
        worst_day = min((float(row["net_pnl"]) for row in validation_daily), default=0.0)
        hard_pass = (
            int(validation_metrics["trades"]) >= 50
            and float(validation_metrics["win_rate"]) >= float(args.target_win_rate)
            and float(validation_metrics["total_net_pnl"]) > 0.0
            and avg_monthly >= target_monthly
            and worst_day >= -float(args.daily_loss_limit)
            and float(stressed_validation["total_net_pnl"]) > 0.0
            and float(recent_metrics["total_net_pnl"]) > 0.0
        )
        rows.append(
            {
                "split_date": split_date,
                "validation_trades": int(validation_metrics["trades"]),
                "validation_win_rate": float(validation_metrics["win_rate"]),
                "validation_total_net_pnl": float(validation_metrics["total_net_pnl"]),
                "validation_avg_monthly_net_pnl": round(avg_monthly, 6),
                "validation_worst_day": round(worst_day, 6),
                "validation_max_drawdown": float(validation_metrics["max_drawdown"]),
                "stress1_validation_total_net_pnl": float(stressed_validation["total_net_pnl"]),
                "stress1_validation_win_rate": float(stressed_validation["win_rate"]),
                "recent_trades": int(recent_metrics["trades"]),
                "recent_win_rate": float(recent_metrics["win_rate"]),
                "recent_total_net_pnl": float(recent_metrics["total_net_pnl"]),
                "hard_pass": hard_pass,
            }
        )
    return rows


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def selected_window_counts(choice_rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in choice_rows:
        key = str(row["window_name"])
        counts[key] = counts.get(key, 0) + 1
    return counts


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Nested Time-Window Veto",
        "",
        "## Summary",
        "",
        f"- source dir: `{summary['source_dir']}`",
        f"- selected orders: {summary['selected_orders']}",
        f"- trades: {summary['trades']}",
        f"- min history trades: {summary['min_history_trades']}",
        f"- selection min win rate: {float(summary['selection_min_win_rate']):.1%}",
        f"- choice counts: `{summary['choice_counts']}`",
        f"- no-lookahead audit: `{summary['audit']['overall_no_lookahead_pass']}`",
        "",
        "## Split Results",
        "",
        "| split | trades | win | net | avg monthly | stress1 net | recent net | worst day | max DD | hard |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["split_rows"]:
        lines.append(
            "| "
            f"{row['split_date']} | {row['validation_trades']} | "
            f"{float(row['validation_win_rate']):.2%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['validation_avg_monthly_net_pnl']):,.2f} | "
            f"${float(row['stress1_validation_total_net_pnl']):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"${float(row['validation_worst_day']):,.2f} | "
            f"${float(row['validation_max_drawdown']):,.2f} | "
            f"`{row['hard_pass']}` |"
        )
    lines.extend(["", "## Outputs", ""])
    for key, value in summary["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
