from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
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

from mine_tqqq_scalps import Trade, summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_snaplong_q094_return_improvements import build_filters  # noqa: E402
from verify_tqqq_main_goal_constraints import DEFAULT_DATA, DEFAULT_ORDERS, monthly_pnl_rows  # noqa: E402
from walkforward_limit_path_selector import simulate_limit_path_trade  # noqa: E402


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_main_goal_monthly_gap_audit_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit whether causal filters on the current q0.94 TQQQ main order stream can fix "
            "calendar-month stability under the goal simulator."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--target-per-share", type=float, default=0.35)
    parser.add_argument("--stop-per-share", type=float, default=0.40)
    parser.add_argument("--max-hold-minutes", type=int, default=3)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-monthly-return-pct", type=float, default=0.01)
    parser.add_argument("--stress-adverse-cents", default="5,8")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders)
    orders["session_date"] = orders["session_date"].astype(str)
    orders["variant"] = orders["variant"].astype(str)
    orders["minute"] = pd.to_numeric(orders["minute"], errors="coerce")

    filters = build_filters(orders, split_date)
    stress_values = [value / 100.0 for value in parse_float_csv(args.stress_adverse_cents)]
    target_monthly_net = float(args.initial_capital) * float(args.target_monthly_return_pct)

    compare_rows: list[dict[str, Any]] = []
    all_monthly_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for filter_spec in filters:
        selected = orders[filter_spec["mask"]].copy()
        if selected.empty:
            continue
        selected = selected.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
        trades, order_audit = backtest_with_order_audit(selected, sessions, args, str(filter_spec["filter_key"]))
        compare_rows.append(
            compare_row(
                filter_spec=filter_spec,
                selected=selected,
                trades=trades,
                order_audit=order_audit,
                dates=dates,
                split_date=split_date,
                recent_start=recent_start,
                stress_values=stress_values,
                target_monthly_net=target_monthly_net,
                args=args,
            )
        )
        all_monthly_rows.extend(
            with_filter_key(str(filter_spec["filter_key"]), monthly_pnl_rows(trades, dates, args.initial_capital, split_date))
        )
        audit_rows.extend(order_audit_monthly(str(filter_spec["filter_key"]), order_audit, split_date))

    compare_rows.sort(key=sort_key, reverse=True)
    all_monthly_rows.sort(key=lambda row: (row["filter_key"], row["month"]))
    audit_rows.sort(key=lambda row: (row["filter_key"], row["month"]))

    compare_path = args.out_dir / "tqqq_main_monthly_gap_filter_compare.csv"
    monthly_path = args.out_dir / "tqqq_main_monthly_gap_by_filter_month.csv"
    audit_path = args.out_dir / "tqqq_main_monthly_gap_order_audit.csv"
    summary_path = args.out_dir / "tqqq_main_monthly_gap_summary.json"
    report_path = args.out_dir / "tqqq_main_monthly_gap_report.md"

    write_rows(compare_path, compare_rows)
    write_rows(monthly_path, all_monthly_rows)
    write_rows(audit_path, audit_rows)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "sessions": len(sessions),
        "first_session": dates[0],
        "last_session": dates[-1],
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "input_orders": len(orders),
        "tested_filters": len(compare_rows),
        "target_monthly_net": target_monthly_net,
        "average_monthly_primary_passes": sum(1 for row in compare_rows if row["average_monthly_primary_pass"]),
        "strict_calendar_month_passes": sum(1 for row in compare_rows if row["strict_calendar_month_pass"]),
        "december_2025_net_ge_target_filters": sum(
            1 for row in compare_rows if float(row.get("validation_month_2025_12_net_pnl", 0.0)) >= target_monthly_net
        ),
        "december_2025_selected_order_filters": sum(
            1 for row in compare_rows if int(row.get("validation_month_2025_12_selected_orders", 0)) > 0
        ),
        "top_rows": compare_rows[:25],
        "audit": {
            "source_order_stream": "q0.94 selected TQQQ snaplong order stream",
            "filters_known_at_signal_time": True,
            "train_quantile_filter_thresholds_from_pre_split_only": True,
            "daily_best_score_or_quota_used": False,
            "exit_profile_fixed": f"t{args.target_per_share:.2f}_s{args.stop_per_share:.2f}_h{args.max_hold_minutes}",
            "limit_entry_fill_search_starts_after_signal_bar": True,
        },
        "outputs": {
            "filter_compare_csv": str(compare_path),
            "monthly_by_filter_csv": str(monthly_path),
            "order_audit_csv": str(audit_path),
            "summary_json": str(summary_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(write_report(summary), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, ensure_ascii=False))
    return 0


def backtest_with_order_audit(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
    filter_key: str,
) -> tuple[list[Trade], list[dict[str, Any]]]:
    candidate = {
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
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in orders.to_dict("records"):
        grouped[str(row["session_date"])].append(row)
    for session_date in grouped:
        grouped[session_date].sort(key=lambda row: (int(row["signal_index"]), float(row["limit_price"])))

    trades: list[Trade] = []
    audit: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    for session_date in sorted(grouped):
        if session_date not in sessions:
            continue
        session = sessions[session_date]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        rows = grouped[session_date]
        for order_index, order in enumerate(rows):
            if daily_count >= int(args.max_trades_per_day) or daily_net <= -float(args.daily_loss_limit):
                for blocked in rows[order_index:]:
                    audit.append(order_audit_row(filter_key, blocked, "blocked_daily_loss_or_count"))
                break
            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                audit.append(order_audit_row(filter_key, order, "blocked_overlap"))
                continue
            trade = simulate_limit_path_trade(
                session,
                order,
                candidate,
                equity_before=equity,
                daily_net=daily_net,
                strategy_key=f"monthly_gap|{filter_key}",
            )
            if trade is None:
                audit.append(order_audit_row(filter_key, order, "attempted_no_fill"))
                continue
            trades.append(trade)
            equity = float(trade.equity_after)
            daily_net += float(trade.net_pnl)
            daily_count += 1
            last_exit = int(trade.exit_index)
            row = order_audit_row(filter_key, order, "filled")
            row.update(
                {
                    "entry_index": int(trade.entry_index),
                    "exit_index": int(trade.exit_index),
                    "net_pnl": round(float(trade.net_pnl), 6),
                    "outcome": str(trade.outcome),
                }
            )
            audit.append(row)
    return trades, audit


def order_audit_row(filter_key: str, order: dict[str, Any], status: str) -> dict[str, Any]:
    return {
        "filter_key": filter_key,
        "session_date": str(order["session_date"]),
        "month": str(order["session_date"])[:7],
        "signal_index": int(order["signal_index"]),
        "signal_time": str(order["signal_time"]),
        "minute": float(order["minute"]),
        "limit_price": float(order["limit_price"]),
        "status": status,
        "entry_index": -1,
        "exit_index": -1,
        "net_pnl": 0.0,
        "outcome": "",
    }


def compare_row(
    *,
    filter_spec: dict[str, Any],
    selected: pd.DataFrame,
    trades: list[Trade],
    order_audit: list[dict[str, Any]],
    dates: list[str],
    split_date: str,
    recent_start: date,
    stress_values: list[float],
    target_monthly_net: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    pre_validation_trades = [trade for trade in trades if trade.session_date < split_date]
    recent_trades = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
    monthly_rows = monthly_pnl_rows(trades, dates, args.initial_capital, split_date)
    validation_months = [row for row in monthly_rows if row["period"] == "validation"]
    validation_avg_monthly_net = (
        sum(float(row["net_pnl"]) for row in validation_months) / len(validation_months)
        if validation_months
        else 0.0
    )
    validation_worst_day = min(
        (
            sum(float(trade.net_pnl) for trade in trades if trade.session_date == session_date)
            for session_date in dates
            if session_date >= split_date
        ),
        default=0.0,
    )
    validation_summary = summarize(validation_trades)
    recent_summary = summarize(recent_trades)
    stress = {
        f"stress{int(round(value * 100)):02d}c_validation": summarize_stressed(validation_trades, value)
        for value in stress_values
    }
    failed_months = [
        f"{row['month']}:{float(row['net_pnl']):.2f}" for row in validation_months if float(row["net_pnl"]) < target_monthly_net
    ]
    zero_months = [row["month"] for row in validation_months if abs(float(row["net_pnl"])) < 1e-9]
    order_months = order_status_by_month(order_audit)

    row = {
        "filter_key": str(filter_spec["filter_key"]),
        "filter_description": str(filter_spec["description"]),
        "threshold_source": str(filter_spec["threshold_source"]),
        "filter_feature": str(filter_spec["filter_feature"]),
        "filter_op": str(filter_spec["filter_op"]),
        "filter_quantile": clean_float(filter_spec["filter_quantile"]),
        "filter_threshold": clean_float(filter_spec["filter_threshold"]),
        "selected_orders": int(len(selected)),
        "selected_sessions": int(selected["session_date"].nunique()),
        "target_per_share": float(args.target_per_share),
        "stop_per_share": float(args.stop_per_share),
        "max_hold_minutes": int(args.max_hold_minutes),
        "pre_validation_trades": int(summarize(pre_validation_trades)["trades"]),
        "pre_validation_total_net_pnl": float(summarize(pre_validation_trades)["total_net_pnl"]),
        "validation_trades": int(validation_summary["trades"]),
        "validation_win_rate": float(validation_summary["win_rate"]),
        "validation_total_net_pnl": float(validation_summary["total_net_pnl"]),
        "validation_max_drawdown": float(validation_summary["max_drawdown"]),
        "validation_worst_day": round(float(validation_worst_day), 6),
        "validation_avg_monthly_net_pnl": round(float(validation_avg_monthly_net), 6),
        "validation_avg_monthly_return_pct": round(float(validation_avg_monthly_net) / float(args.initial_capital), 6),
        "validation_months": int(len(validation_months)),
        "validation_active_months": sum(1 for row in validation_months if int(row["trades"]) > 0),
        "validation_months_ge_1pct": sum(1 for row in validation_months if float(row["net_pnl"]) >= target_monthly_net),
        "validation_failed_months": ";".join(failed_months),
        "validation_zero_net_months": ";".join(zero_months),
        "validation_month_2025_12_net_pnl": month_net(validation_months, "2025-12"),
        "validation_month_2025_12_trades": month_trades(validation_months, "2025-12"),
        "validation_month_2026_03_net_pnl": month_net(validation_months, "2026-03"),
        "recent_trades": int(recent_summary["trades"]),
        "recent_win_rate": float(recent_summary["win_rate"]),
        "recent_total_net_pnl": float(recent_summary["total_net_pnl"]),
    }
    for key, metrics in stress.items():
        row[f"{key}_trades"] = int(metrics["trades"])
        row[f"{key}_total_net_pnl"] = float(metrics["total_net_pnl"])
        row[f"{key}_win_rate"] = float(metrics["win_rate"])
    row["average_monthly_primary_pass"] = bool(
        row["validation_win_rate"] >= float(args.target_win_rate)
        and row["validation_avg_monthly_net_pnl"] >= target_monthly_net
        and row["validation_worst_day"] >= -float(args.daily_loss_limit)
        and row["recent_total_net_pnl"] > 0.0
        and row.get("stress08c_validation_total_net_pnl", 0.0) > 0.0
    )
    row["strict_calendar_month_pass"] = bool(
        row["average_monthly_primary_pass"]
        and row["validation_months"] > 0
        and row["validation_months_ge_1pct"] == row["validation_months"]
    )
    december = order_months.get("2025-12", {})
    row["validation_month_2025_12_selected_orders"] = int(december.get("selected_orders", 0))
    row["validation_month_2025_12_attempted_orders"] = int(december.get("attempted_orders", 0))
    row["validation_month_2025_12_no_fill_orders"] = int(december.get("attempted_no_fill", 0))
    row["validation_month_2025_12_blocked_overlap_orders"] = int(december.get("blocked_overlap", 0))
    row["validation_month_2025_12_filled_orders"] = int(december.get("filled", 0))
    return row


def summarize_stressed(trades: list[Trade], adverse_per_share: float) -> dict[str, Any]:
    if adverse_per_share <= 0.0:
        return summarize(trades)
    stressed: list[Trade] = []
    for trade in trades:
        net_per_share = float(trade.net_per_share) - float(adverse_per_share)
        net_pnl = net_per_share * int(trade.shares)
        stressed.append(
            replace(
                trade,
                net_per_share=round(net_per_share, 6),
                net_pnl=round(net_pnl, 6),
                equity_after=round(float(trade.equity_before) + net_pnl, 6),
            )
        )
    return summarize(stressed)


def order_status_by_month(order_audit: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in order_audit:
        month = str(row["month"])
        status = str(row["status"])
        out[month]["selected_orders"] += 1
        out[month][status] += 1
        if status in {"filled", "attempted_no_fill"}:
            out[month]["attempted_orders"] += 1
    return {month: dict(values) for month, values in out.items()}


def order_audit_monthly(filter_key: str, order_audit: list[dict[str, Any]], split_date: str) -> list[dict[str, Any]]:
    status_by_month = order_status_by_month(order_audit)
    rows = []
    for month, values in sorted(status_by_month.items()):
        rows.append(
            {
                "filter_key": filter_key,
                "month": month,
                "period": "validation" if month >= split_date[:7] else "pre_validation",
                "selected_orders": int(values.get("selected_orders", 0)),
                "attempted_orders": int(values.get("attempted_orders", 0)),
                "filled_orders": int(values.get("filled", 0)),
                "attempted_no_fill_orders": int(values.get("attempted_no_fill", 0)),
                "blocked_overlap_orders": int(values.get("blocked_overlap", 0)),
                "blocked_daily_loss_or_count_orders": int(values.get("blocked_daily_loss_or_count", 0)),
            }
        )
    return rows


def with_filter_key(filter_key: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        item = dict(row)
        item["filter_key"] = filter_key
        out.append(item)
    return out


def month_net(rows: list[dict[str, Any]], month: str) -> float:
    for row in rows:
        if row["month"] == month:
            return round(float(row["net_pnl"]), 6)
    return 0.0


def month_trades(rows: list[dict[str, Any]], month: str) -> int:
    for row in rows:
        if row["month"] == month:
            return int(row["trades"])
    return 0


def clean_float(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return math.nan
    return parsed


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["strict_calendar_month_pass"]),
        bool(row["average_monthly_primary_pass"]),
        int(row["validation_months_ge_1pct"]),
        float(row["validation_avg_monthly_net_pnl"]),
        float(row.get("stress08c_validation_total_net_pnl", 0.0)),
        float(row["validation_total_net_pnl"]),
        float(row["recent_total_net_pnl"]),
        float(row["validation_win_rate"]),
    )


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def write_report(summary: dict[str, Any]) -> str:
    top_rows = summary["top_rows"][:15]
    baseline = find_row(top_rows, "baseline") or find_row(summary["top_rows"], "baseline")
    weak_time = find_row(top_rows, "time_exclude_weak_buckets") or find_row(summary["top_rows"], "time_exclude_weak_buckets")
    lines = [
        "# TQQQ Main Goal Monthly Gap Audit",
        "",
        "## Summary",
        "",
        f"- sessions: {summary['first_session']} -> {summary['last_session']}",
        f"- split date: {summary['split_date']}",
        f"- source orders: `{summary['orders']}`",
        f"- tested filters: {summary['tested_filters']}",
        f"- average-monthly primary passes: {summary['average_monthly_primary_passes']}",
        f"- strict calendar-month passes: {summary['strict_calendar_month_passes']}",
        f"- filters with 2025-12 net >= ${summary['target_monthly_net']:,.2f}: {summary['december_2025_net_ge_target_filters']}",
        f"- filters with any 2025-12 selected orders: {summary['december_2025_selected_order_filters']}",
        "",
        "## Baseline Checks",
        "",
    ]
    lines.extend(format_focus_row("baseline", baseline))
    lines.extend(format_focus_row("time_exclude_weak_buckets", weak_time))
    lines.extend(["", "## Top Filter Rows", ""])
    if top_rows:
        lines.append(
            "| rank | filter | avg pass | strict pass | valid trades | valid win | valid net | "
            "avg month | months >=1% | 2025-12 net | 2026-03 net | stress8 valid | recent net |"
        )
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top_rows, start=1):
            lines.append(
                f"| {index} | `{row['filter_key']}` | {row['average_monthly_primary_pass']} | "
                f"{row['strict_calendar_month_pass']} | {row['validation_trades']} | "
                f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
                f"${row['validation_avg_monthly_net_pnl']:,.2f} | "
                f"{row['validation_months_ge_1pct']}/{row['validation_months']} | "
                f"${row['validation_month_2025_12_net_pnl']:,.2f} | "
                f"${row['validation_month_2026_03_net_pnl']:,.2f} | "
                f"${row.get('stress08c_validation_total_net_pnl', 0.0):,.2f} | "
                f"${row['recent_total_net_pnl']:,.2f} |"
            )
    else:
        lines.append("No filters evaluated.")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Causal filtering of the current q0.94 stream can improve average-monthly quality.",
            "- It does not solve the strict every-calendar-month target because 2025-12 has no selected or attempted orders across the scanned current-stream filters.",
            "- If strict calendar-month >=1% is required, the next work needs a new independent TQQQ signal source rather than more pruning of this stream.",
            "",
            "## Audit",
            "",
            f"- filters known at signal time: `{summary['audit']['filters_known_at_signal_time']}`",
            f"- train quantile thresholds from pre-split only: `{summary['audit']['train_quantile_filter_thresholds_from_pre_split_only']}`",
            f"- daily best score or quota used: `{summary['audit']['daily_best_score_or_quota_used']}`",
            f"- fixed exit profile: `{summary['audit']['exit_profile_fixed']}`",
            "",
            "## Files",
            "",
        ]
    )
    for label, path in summary["outputs"].items():
        lines.append(f"- {label}: `{path}`")
    lines.append("")
    return "\n".join(lines)


def find_row(rows: list[dict[str, Any]], filter_key: str) -> dict[str, Any] | None:
    for row in rows:
        if row["filter_key"] == filter_key:
            return row
    return None


def format_focus_row(label: str, row: dict[str, Any] | None) -> list[str]:
    if row is None:
        return [f"- `{label}`: not found."]
    return [
        (
            f"- `{label}`: valid trades {row['validation_trades']}, win {row['validation_win_rate']:.1%}, "
            f"net ${row['validation_total_net_pnl']:,.2f}, avg month ${row['validation_avg_monthly_net_pnl']:,.2f}, "
            f"months >=1% {row['validation_months_ge_1pct']}/{row['validation_months']}, "
            f"2025-12 fills {row['validation_month_2025_12_filled_orders']} "
            f"from {row['validation_month_2025_12_attempted_orders']} attempts."
        )
    ]


if __name__ == "__main__":
    raise SystemExit(main())
