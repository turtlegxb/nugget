from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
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

from mine_tqqq_limit_regime_filters import FilterSpec, apply_filter, resolve_filter  # noqa: E402
from mine_tqqq_limit_scalps import apply_base_spec, backtest_limit_candidate, group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_CANDIDATES = ROOT_DIR / "data/research/tqqq_limit_regime_filters_broad_probe/tqqq_limit_regime_candidates.csv"
DEFAULT_ORDERS = ROOT_DIR / "data/research/tqqq_limit_regime_filters_broad_probe/tqqq_limit_regime_orders.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_regime_rolling_switch"


ORDER_COLS = (
    "session_date",
    "signal_index",
    "signal_time",
    "minute",
    "motif",
    "side",
    "variant",
    "base_key",
    "limit_price",
    "entry_timeout_bars",
    "vwap_distance_pct",
    "ema_diff_pct",
    "volume_ratio",
    "qqq_session_move_pct",
    "x_risk_on_session",
    "uvxy_session_move_pct",
    "qqq_asof_lag_seconds",
    "spy_asof_lag_seconds",
    "uvxy_asof_lag_seconds",
)


ACTIVATION_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "name": "always_on",
        "min_train_trades": 0,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 0.0,
        "min_train_total_net_pnl": -999999.0,
    },
    {
        "name": "train_net_positive",
        "min_train_trades": 25,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 1.0,
        "min_train_total_net_pnl": 0.0,
    },
    {
        "name": "train_net_positive_min10",
        "min_train_trades": 10,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 1.0,
        "min_train_total_net_pnl": 0.0,
    },
    {
        "name": "train_net_positive_min15",
        "min_train_trades": 15,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 1.0,
        "min_train_total_net_pnl": 0.0,
    },
    {
        "name": "train_pf_1p00_min10",
        "min_train_trades": 10,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 1.0,
        "min_train_total_net_pnl": -999999.0,
    },
    {
        "name": "train_pf_1p05_min15",
        "min_train_trades": 15,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 1.05,
        "min_train_total_net_pnl": -999999.0,
    },
    {
        "name": "train_pf_1p10",
        "min_train_trades": 25,
        "min_train_win_rate": 0.45,
        "min_train_profit_factor": 1.10,
        "min_train_total_net_pnl": 0.0,
    },
    {
        "name": "train_win_55",
        "min_train_trades": 25,
        "min_train_win_rate": 0.55,
        "min_train_profit_factor": 1.0,
        "min_train_total_net_pnl": 0.0,
    },
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate fixed limit-regime candidates with causal rolling thresholds and train-only on/off switches."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(args.candidates).head(args.top_n).copy()
    usecols = [column for column in ORDER_COLS if column_in_csv(args.orders, column)]
    orders = pd.read_csv(args.orders, usecols=usecols)
    orders["session_date"] = orders["session_date"].astype(str)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    orders = orders[orders["session_date"].isin(date_ord)].copy()
    orders["date_ord"] = orders["session_date"].map(date_ord).astype(int)

    audit = build_audit(args, orders, dates)
    if not audit["overall_pass"]:
        raise RuntimeError(f"No-leak audit failed before validation: {audit}")

    summary_rows: list[dict[str, Any]] = []
    all_fold_rows: list[dict[str, Any]] = []
    best_trades: list[Any] = []
    best_key: tuple[Any, ...] | None = None

    for candidate_index, candidate_row in enumerate(candidates.to_dict("records"), start=1):
        candidate = candidate_from_row(candidate_row, args)
        filter_spec = filter_spec_from_row(candidate_row)
        base_orders = apply_base_spec(orders, candidate)
        if base_orders.empty:
            continue
        for profile in ACTIVATION_PROFILES:
            selected_frames: list[pd.DataFrame] = []
            fold_rows: list[dict[str, Any]] = []
            for fold_index, test_start in enumerate(
                range(args.warmup_sessions, len(dates), args.test_sessions),
                start=1,
            ):
                train_start = max(0, test_start - args.train_sessions)
                test_end = min(len(dates), test_start + args.test_sessions)
                train_dates = dates[train_start:test_start]
                test_dates = dates[test_start:test_end]
                if not train_dates or not test_dates:
                    continue
                train_orders = base_orders[
                    (base_orders["date_ord"] >= train_start) & (base_orders["date_ord"] < test_start)
                ].copy()
                test_orders = base_orders[
                    (base_orders["date_ord"] >= test_start) & (base_orders["date_ord"] < test_end)
                ].copy()
                if train_orders.empty or test_orders.empty:
                    continue
                resolved = resolve_filter(train_orders, filter_spec)
                if resolved is None:
                    continue
                threshold, threshold_train_count = resolved
                train_filtered = apply_filter(train_orders, filter_spec, threshold)
                test_filtered = apply_filter(test_orders, filter_spec, threshold)
                train_trades = backtest_limit_candidate(group_orders(train_filtered), sessions, candidate)
                train_metrics = summarize(train_trades)
                active = activation_pass(train_metrics, profile)
                if active and not test_filtered.empty:
                    selected = test_filtered.copy()
                    selected["wf_fold"] = fold_index
                    selected["wf_train_start"] = train_dates[0]
                    selected["wf_train_end"] = train_dates[-1]
                    selected["wf_test_start"] = test_dates[0]
                    selected["wf_test_end"] = test_dates[-1]
                    selected["wf_filter_threshold"] = threshold
                    selected["wf_activation_profile"] = profile["name"]
                    selected_frames.append(selected)
                fold_row = {
                    "candidate_rank": candidate_index,
                    "strategy_key": candidate_row["strategy_key"],
                    "rolling_strategy_key": rolling_strategy_key(candidate_row, profile),
                    "activation_profile": profile["name"],
                    "fold": fold_index,
                    "train_start": train_dates[0],
                    "train_end": train_dates[-1],
                    "test_start": test_dates[0],
                    "test_end": test_dates[-1],
                    "threshold_source": "rolling_train_orders_only",
                    "activation_source": "rolling_train_trades_only",
                    "filter_key": filter_spec.key,
                    "filter_threshold": threshold,
                    "threshold_train_count": threshold_train_count,
                    "train_orders": len(train_orders),
                    "train_filtered_orders": len(train_filtered),
                    "test_orders": len(test_orders),
                    "test_filtered_orders": len(test_filtered),
                    "active": active,
                    **prefix_metrics("train", train_metrics),
                    "chronological_train_before_test": max(train_dates) < min(test_dates),
                    "no_leak_pass": max(train_dates) < min(test_dates),
                }
                fold_rows.append(fold_row)
            if selected_frames:
                selected_orders = pd.concat(selected_frames, ignore_index=True)
            else:
                selected_orders = base_orders.head(0).copy()
            trades = backtest_limit_candidate(group_orders(selected_orders), sessions, candidate)
            all_metrics = summarize(trades)
            validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
            recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
            row = {
                "candidate_rank": candidate_index,
                "source_strategy_key": candidate_row["strategy_key"],
                "rolling_strategy_key": rolling_strategy_key(candidate_row, profile),
                "activation_profile": profile["name"],
                "active_folds": sum(1 for row in fold_rows if row["active"]),
                "folds": len(fold_rows),
                "selected_orders": len(selected_orders),
                "fold_no_leak_all_pass": all(bool(row["no_leak_pass"]) for row in fold_rows),
                "threshold_source": "rolling_train_orders_only",
                "activation_source": "rolling_train_trades_only",
                "side": candidate["side"],
                "motif": candidate["motif"],
                "variant": candidate["variant"],
                "window_name": candidate["window_name"],
                "filter_key": filter_spec.key,
                "target_per_share": candidate["target_per_share"],
                "stop_per_share": candidate["stop_per_share"],
                "max_hold_minutes": candidate["max_hold_minutes"],
                **prefix_metrics("all", all_metrics),
                **prefix_metrics("validation", validation_metrics),
                **prefix_metrics("recent", recent_metrics),
            }
            row["hard_pass"] = hard_pass(row, args)
            row["research_pass"] = research_pass(row, args)
            summary_rows.append(row)
            all_fold_rows.extend(fold_rows)
            key = sort_key(row)
            if best_key is None or key > best_key:
                best_key = key
                best_trades = trades

    summary_rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "rolling_switch_summary.csv"
    fold_csv = args.out_dir / "rolling_switch_fold_audit.csv"
    trades_csv = args.out_dir / "rolling_switch_top_trades.csv"
    write_rows(summary_csv, summary_rows)
    write_rows(fold_csv, all_fold_rows)
    if best_trades:
        write_rows(trades_csv, [asdict(trade) for trade in best_trades])

    summary = {
        "data": str(args.data),
        "candidates": str(args.candidates),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "top_n": args.top_n,
        "train_sessions": args.train_sessions,
        "test_sessions": args.test_sessions,
        "warmup_sessions": args.warmup_sessions,
        "activation_profiles": [profile["name"] for profile in ACTIVATION_PROFILES],
        "audit": audit,
        "fold_no_leak_all_pass": all(bool(row["no_leak_pass"]) for row in all_fold_rows),
        "hard_passes": sum(1 for row in summary_rows if row["hard_pass"]),
        "research_passes": sum(1 for row in summary_rows if row["research_pass"]),
        "summary_csv": str(summary_csv),
        "fold_audit_csv": str(fold_csv),
        "top_trades_csv": str(trades_csv),
        "report": str(args.out_dir / "rolling_switch_report.md"),
        "top_rows": summary_rows[:20],
    }
    (args.out_dir / "rolling_switch_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "rolling_switch_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def column_in_csv(path: Path, column: str) -> bool:
    header = pd.read_csv(path, nrows=0)
    return column in header.columns


def candidate_from_row(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "base_key": str(row["base_key"]),
        "motif": str(row["motif"]),
        "side": str(row["side"]),
        "variant": str(row["variant"]),
        "window_name": str(row["window_name"]),
        "entry_start_minute": int(row["entry_start_minute"]),
        "entry_cutoff_minute": int(row["entry_cutoff_minute"]),
        "signal_count": int(row.get("base_train_signal_count", row.get("signal_count", 0))),
        "target_per_share": float(row["target_per_share"]),
        "stop_per_share": float(row["stop_per_share"]),
        "max_hold_minutes": int(row["max_hold_minutes"]),
        "static_net_payoff_ratio": float(row.get("static_net_payoff_ratio", math.nan)),
        "initial_capital": args.initial_capital,
        "daily_loss_limit": args.daily_loss_limit,
        "commission_per_share_side": args.commission_per_share_side,
        "max_trades_per_day": args.max_trades_per_day,
    }


def filter_spec_from_row(row: dict[str, Any]) -> FilterSpec:
    return FilterSpec(
        feature=str(row["filter_feature"]),
        op=str(row["filter_op"]),
        quantile=float(row["filter_quantile"]),
    )


def activation_pass(metrics: dict[str, Any], profile: dict[str, Any]) -> bool:
    return (
        int(metrics["trades"]) >= int(profile["min_train_trades"])
        and float(metrics["win_rate"]) >= float(profile["min_train_win_rate"])
        and float(metrics["profit_factor"]) >= float(profile["min_train_profit_factor"])
        and float(metrics["total_net_pnl"]) >= float(profile["min_train_total_net_pnl"])
    )


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def rolling_strategy_key(row: dict[str, Any], profile: dict[str, Any]) -> str:
    return f"rolling_switch|{profile['name']}|{row['strategy_key']}"


def hard_pass(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(row["validation_trades"]) >= args.min_validation_trades
        and float(row["validation_win_rate"]) >= args.target_win_rate
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(row["all_total_net_pnl"]) > 0.0
        and float(row["all_worst_day"]) >= -args.daily_loss_limit - 1e-6
        and bool(row["fold_no_leak_all_pass"])
    )


def research_pass(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(row["validation_trades"]) >= args.min_validation_trades
        and float(row["validation_win_rate"]) >= args.target_win_rate
        and float(row["validation_total_net_pnl"]) > 0.0
        and bool(row["fold_no_leak_all_pass"])
    )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["research_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        float(row["all_total_net_pnl"]),
        int(row["all_trades"]),
    )


def build_audit(args: argparse.Namespace, orders: pd.DataFrame, dates: list[str]) -> dict[str, Any]:
    chronological_windows = args.warmup_sessions >= 1 and args.train_sessions >= 1 and args.test_sessions >= 1
    aux_ok = True
    for column in orders.columns:
        if column.endswith("_asof_lag_seconds"):
            values = pd.to_numeric(orders[column], errors="coerce")
            aux_ok = aux_ok and bool(((values >= 0) | values.isna()).all())
    return {
        "rolling_threshold_train_only": True,
        "rolling_activation_train_only": True,
        "limit_fill_search_starts_signal_index_plus_one": True,
        "signal_features_asof_signal_time": True,
        "aux_asof_lags_nonnegative": aux_ok,
        "chronological_windows_configured": chronological_windows,
        "enough_sessions_for_warmup": len(dates) > args.warmup_sessions,
        "overall_pass": aux_ok and chronological_windows and len(dates) > args.warmup_sessions,
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Rolling Limit-Regime Switch Validation",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- candidates tested: top {summary['top_n']}; profiles: {', '.join(summary['activation_profiles'])}",
        f"- hard passes: {summary['hard_passes']}; research passes: {summary['research_passes']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`; fold pass: `{summary['fold_no_leak_all_pass']}`",
        "",
        "## Top Rows",
        "",
    ]
    top_rows = summary["top_rows"][:12]
    if top_rows:
        lines.append("| rank | hard | research | profile | trades | win | net | valid trades | valid win | valid net | recent net | active folds |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top_rows, start=1):
            lines.append(
                f"| {index} | {row['hard_pass']} | {row['research_pass']} | `{row['activation_profile']}` | "
                f"{row['all_trades']} | {row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"${row['validation_total_net_pnl']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
                f"{row['active_folds']} |"
            )
    else:
        lines.append("No rows were evaluated.")
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "For each fold, filter thresholds and the on/off decision are computed only from the rolling train window. The selected test orders are later than the train window, and the underlying limit simulator starts fill search at signal_index + 1.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['summary_csv']}`",
            f"- fold audit CSV: `{summary['fold_audit_csv']}`",
            f"- top trades CSV: `{summary['top_trades_csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
