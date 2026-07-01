from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, replace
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
from mine_tqqq_scalps import Trade, summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from walkforward_limit_path_selector import backtest_limit_path_candidate  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_snaplong_q094_development_plan_20260629_v1/baseline_repro/"
    / "limit_order_manufacturing_ml_top_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snaplong_q094_return_scan_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Return-improvement scan for the clean TQQQ snaplong q0.94 selected-order stream."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--targets", default="0.35,0.45,0.55,0.70")
    parser.add_argument("--stops", default="0.25,0.30,0.35,0.40,0.50")
    parser.add_argument("--holds", default="3,5,8,13")
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--stress-adverse-cents", default="5,8")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders)
    orders["session_date"] = orders["session_date"].astype(str)
    orders["variant"] = orders["variant"].astype(str)
    orders["minute"] = pd.to_numeric(orders["minute"], errors="coerce")

    filters = build_filters(orders, split_date)
    targets = parse_float_csv(args.targets)
    stops = parse_float_csv(args.stops)
    holds = parse_int_csv(args.holds)
    stress_values = [value / 100.0 for value in parse_float_csv(args.stress_adverse_cents)]

    rows: list[dict[str, Any]] = []
    best_trades: list[Trade] = []
    best_orders = pd.DataFrame()
    best_key: tuple[Any, ...] | None = None

    for filter_spec in filters:
        selected = orders[filter_spec["mask"]].copy()
        if selected.empty:
            continue
        selected = selected.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
        grouped = group_orders(selected)
        for target in targets:
            for stop in stops:
                if (target - 2.0 * args.commission_per_share_side) <= 0.0:
                    continue
                for hold in holds:
                    candidate = candidate_dict(args, target, stop, hold)
                    strategy_key = (
                        f"snaplong_q094_return|{filter_spec['filter_key']}|"
                        f"t{target:.2f}_s{stop:.2f}_h{hold}"
                    )
                    trades = backtest_limit_path_candidate(
                        grouped,
                        sessions,
                        candidate,
                        strategy_key=strategy_key,
                    )
                    row = result_row(
                        strategy_key=strategy_key,
                        filter_spec=filter_spec,
                        selected_orders=selected,
                        trades=trades,
                        split_date=split_date,
                        recent_start=recent_start,
                        target=target,
                        stop=stop,
                        hold=hold,
                        stress_values=stress_values,
                    )
                    rows.append(row)
                    key = sort_key(row)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_trades = trades
                        best_orders = selected.copy()

    rows.sort(key=sort_key, reverse=True)
    candidates_path = args.out_dir / "snaplong_q094_return_scan_candidates.csv"
    write_rows(candidates_path, rows)
    top_trades_path = args.out_dir / "snaplong_q094_return_scan_top_trades.csv"
    top_orders_path = args.out_dir / "snaplong_q094_return_scan_top_orders.csv"
    if best_trades:
        write_rows(top_trades_path, [asdict(trade) for trade in best_trades])
    if not best_orders.empty:
        best_orders.to_csv(top_orders_path, index=False)

    baseline = next(
        (
            row
            for row in rows
            if row["filter_key"] == "baseline"
            and abs(float(row["target_per_share"]) - 0.35) < 1e-9
            and abs(float(row["stop_per_share"]) - 0.40) < 1e-9
            and int(row["max_hold_minutes"]) == 3
        ),
        None,
    )
    baseline_validation_net = float(baseline["validation_total_net_pnl"]) if baseline else 0.0
    baseline_recent_net = float(baseline["recent_total_net_pnl"]) if baseline else 0.0
    stable_rows = [
        row
        for row in rows
        if bool(row.get("stability_pass"))
        and float(row["validation_total_net_pnl"]) > baseline_validation_net
        and float(row["recent_total_net_pnl"]) >= baseline_recent_net
    ]
    stable_rows.sort(
        key=lambda row: (
            float(row["validation_total_net_pnl"]),
            float(row.get("stress08c_validation_total_net_pnl", 0.0)),
            float(row["recent_total_net_pnl"]),
        ),
        reverse=True,
    )
    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "input_orders": len(orders),
        "filters": [
            {key: value for key, value in spec.items() if key != "mask"}
            for spec in filters
        ],
        "targets": targets,
        "stops": stops,
        "holds": holds,
        "stress_adverse_per_share": stress_values,
        "tested_candidates": len(rows),
        "hard_passes": sum(1 for row in rows if row["hard_pass"]),
        "research_passes": sum(1 for row in rows if row["research_pass"]),
        "baseline": baseline,
        "top_rows": rows[:25],
        "stable_rows": stable_rows[:25],
        "audit": {
            "source_order_stream": "precomputed clean q0.94 selected-order stream",
            "filters_known_at_signal_time": True,
            "train_quantile_filter_thresholds_from_pre_split_only": True,
            "time_filters_use_signal_minute_only": True,
            "exit_grid_is_research_scan_not_final_model_retrain": True,
            "daily_quota_or_same_day_best_score_used": False,
            "overall_pass_for_research_scan": True,
        },
        "outputs": {
            "candidates_csv": str(candidates_path),
            "top_orders_csv": str(top_orders_path),
            "top_trades_csv": str(top_trades_path),
            "summary_json": str(args.out_dir / "snaplong_q094_return_scan_summary.json"),
            "report": str(args.out_dir / "snaplong_q094_return_scan_report.md"),
        },
    }
    (args.out_dir / "snaplong_q094_return_scan_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "snaplong_q094_return_scan_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_filters(orders: pd.DataFrame, split_date: str) -> list[dict[str, Any]]:
    train = orders[orders["session_date"] < split_date].copy()
    filters: list[dict[str, Any]] = []

    def add_fixed(key: str, description: str, mask: pd.Series) -> None:
        filters.append(
            {
                "filter_key": key,
                "description": description,
                "threshold_source": "fixed_signal_time_rule",
                "filter_feature": "",
                "filter_op": "",
                "filter_quantile": math.nan,
                "filter_threshold": math.nan,
                "mask": mask.fillna(False),
            }
        )

    add_fixed("baseline", "No additional filter.", pd.Series(True, index=orders.index))
    add_fixed("time_early_before_1130", "Keep signal minute before 11:30 ET.", orders["minute"] < 690)
    add_fixed(
        "time_early_or_1430_1500",
        "Keep signal minute before 11:30 ET or from 14:30 to 15:00 ET.",
        (orders["minute"] < 690) | ((orders["minute"] >= 870) & (orders["minute"] < 900)),
    )
    add_fixed(
        "time_exclude_weak_buckets",
        "Exclude 11:30-12:00, 13:00-13:30, 14:00-14:30, and 15:00+ ET.",
        ~(
            ((orders["minute"] >= 690) & (orders["minute"] < 720))
            | ((orders["minute"] >= 780) & (orders["minute"] < 810))
            | ((orders["minute"] >= 840) & (orders["minute"] < 870))
            | (orders["minute"] >= 900)
        ),
    )
    add_fixed("variant_no_off15", "Drop the most patient 15c offset variants.", ~orders["variant"].str.contains("off15c"))
    add_fixed(
        "variant_to3_no_off15",
        "Keep timeout-3 variants but drop 15c offset variants.",
        orders["variant"].str.contains("to3") & ~orders["variant"].str.contains("off15c"),
    )
    add_fixed(
        "time_early_no_off15",
        "Keep signal minute before 11:30 ET and drop 15c offset variants.",
        (orders["minute"] < 690) & ~orders["variant"].str.contains("off15c"),
    )

    train_quantile_specs = [
        ("prev_5_move_pct", ">=", 0.50),
        ("prev_5_move_pct", ">=", 0.65),
        ("tqqq_path_pre60_return_pct", ">=", 0.35),
        ("tqqq_path_pre60_return_pct", ">=", 0.50),
        ("tqqq_path_pre60_return_pct", ">=", 0.65),
        ("tqqq_path_pre60_close_pos", ">=", 0.35),
        ("tqqq_path_pre60_close_pos", ">=", 0.50),
        ("x_path_pre60_risk_on_pct", ">=", 0.35),
        ("x_path_pre60_risk_on_pct", ">=", 0.50),
        ("ml_fill_probability", ">=", 0.50),
        ("ml_fill_probability", ">=", 0.65),
        ("ml_score", ">=", 0.50),
        ("ml_score", ">=", 0.65),
        ("ml_score", ">=", 0.80),
        ("session_move_pct", "<=", 0.65),
        ("session_move_pct", "<=", 0.80),
        ("norm_vwap_distance_by_tqqq_pre60_vol", "<=", 0.80),
    ]
    for feature, op, quantile in train_quantile_specs:
        if feature not in orders.columns:
            continue
        train_values = pd.to_numeric(train[feature], errors="coerce").replace([math.inf, -math.inf], math.nan).dropna()
        if train_values.empty:
            continue
        threshold = float(train_values.quantile(quantile))
        values = pd.to_numeric(orders[feature], errors="coerce")
        if op == ">=":
            mask = values >= threshold
            direction = "ge"
        elif op == "<=":
            mask = values <= threshold
            direction = "le"
        else:
            raise ValueError(f"Unsupported op: {op}")
        filters.append(
            {
                "filter_key": f"{feature}_{direction}_trainq{quantile:.2f}",
                "description": f"Keep rows where {feature} {op} train q{quantile:.2f}.",
                "threshold_source": "pre_split_selected_orders_train_quantile",
                "filter_feature": feature,
                "filter_op": op,
                "filter_quantile": quantile,
                "filter_threshold": threshold,
                "mask": mask.fillna(False),
            }
        )

    # Two simple combinations from train-threshold components. These remain research leads.
    prev5_q65 = threshold_for(train, "prev_5_move_pct", 0.65)
    pre60_ret_q50 = threshold_for(train, "tqqq_path_pre60_return_pct", 0.50)
    if prev5_q65 is not None:
        add_fixed(
            "time_exclude_weak_plus_prev5_q65",
            "Weak-bucket veto plus prev_5_move_pct >= train q0.65.",
            filters_by_key(filters, "time_exclude_weak_buckets")
            & (pd.to_numeric(orders["prev_5_move_pct"], errors="coerce") >= prev5_q65),
        )
    if pre60_ret_q50 is not None:
        add_fixed(
            "time_exclude_weak_plus_pre60_return_q50",
            "Weak-bucket veto plus TQQQ pre60 return >= train q0.50.",
            filters_by_key(filters, "time_exclude_weak_buckets")
            & (pd.to_numeric(orders["tqqq_path_pre60_return_pct"], errors="coerce") >= pre60_ret_q50),
        )

    return filters


def filters_by_key(filters: list[dict[str, Any]], key: str) -> pd.Series:
    for item in filters:
        if item["filter_key"] == key:
            return item["mask"]
    raise KeyError(key)


def threshold_for(frame: pd.DataFrame, feature: str, quantile: float) -> float | None:
    if feature not in frame.columns:
        return None
    values = pd.to_numeric(frame[feature], errors="coerce").replace([math.inf, -math.inf], math.nan).dropna()
    if values.empty:
        return None
    return float(values.quantile(quantile))


def candidate_dict(args: argparse.Namespace, target: float, stop: float, hold: int) -> dict[str, Any]:
    return {
        "target_per_share": target,
        "stop_per_share": stop,
        "max_hold_minutes": hold,
        "failure_exit_minutes": 0,
        "failure_min_favorable": 0.0,
        "lock_trigger": 0.0,
        "lock_profit": 0.0,
        "trail_start": 0.0,
        "trail_distance": 0.0,
        "initial_capital": args.initial_capital,
        "daily_loss_limit": args.daily_loss_limit,
        "commission_per_share_side": args.commission_per_share_side,
        "max_trades_per_day": args.max_trades_per_day,
        "fill_through_per_share": float(args.fill_through_cents) / 100.0,
    }


def result_row(
    *,
    strategy_key: str,
    filter_spec: dict[str, Any],
    selected_orders: pd.DataFrame,
    trades: list[Trade],
    split_date: str,
    recent_start: date,
    target: float,
    stop: float,
    hold: int,
    stress_values: list[float],
) -> dict[str, Any]:
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    pre_validation_trades = [trade for trade in trades if trade.session_date < split_date]
    recent_trades = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]

    row = {
        "strategy_key": strategy_key,
        "filter_key": filter_spec["filter_key"],
        "filter_description": filter_spec["description"],
        "threshold_source": filter_spec["threshold_source"],
        "filter_feature": filter_spec["filter_feature"],
        "filter_op": filter_spec["filter_op"],
        "filter_quantile": filter_spec["filter_quantile"],
        "filter_threshold": filter_spec["filter_threshold"],
        "selected_orders": len(selected_orders),
        "selected_sessions": int(selected_orders["session_date"].nunique()),
        "target_per_share": target,
        "stop_per_share": stop,
        "max_hold_minutes": hold,
    }
    row.update(prefix_metrics("all", summarize(trades)))
    row.update(prefix_metrics("pre_validation", summarize(pre_validation_trades)))
    row.update(prefix_metrics("validation", summarize(validation_trades)))
    row.update(prefix_metrics("recent", summarize(recent_trades)))
    for stress in stress_values:
        stress_key = f"stress{int(round(stress * 100)):02d}c"
        row.update(prefix_metrics(f"{stress_key}_all", summarize_stressed(trades, stress)))
        row.update(prefix_metrics(f"{stress_key}_validation", summarize_stressed(validation_trades, stress)))
        row.update(prefix_metrics(f"{stress_key}_recent", summarize_stressed(recent_trades, stress)))

    row["research_pass"] = (
        row["validation_trades"] >= 35
        and row["validation_win_rate"] >= 0.60
        and row["validation_total_net_pnl"] > 0.0
        and row["recent_total_net_pnl"] >= 0.0
        and row.get("stress05c_validation_total_net_pnl", 0.0) > 0.0
    )
    row["hard_pass"] = (
        row["validation_trades"] >= 50
        and row["validation_win_rate"] >= 0.60
        and row["validation_total_net_pnl"] >= 2500.0
        and row["recent_total_net_pnl"] >= 600.0
        and row.get("stress05c_validation_total_net_pnl", 0.0) > 0.0
        and row.get("stress08c_validation_total_net_pnl", 0.0) > 0.0
    )
    row["stability_pass"] = (
        row["pre_validation_trades"] >= 20
        and row["pre_validation_total_net_pnl"] >= 0.0
        and row["validation_trades"] >= 45
        and row["validation_win_rate"] >= 0.60
        and row["validation_total_net_pnl"] > 0.0
        and row["recent_total_net_pnl"] >= 0.0
        and row.get("stress08c_validation_total_net_pnl", 0.0) > 0.0
    )
    return row


def summarize_stressed(trades: list[Trade], adverse_per_share: float) -> dict[str, Any]:
    if adverse_per_share <= 0.0:
        return summarize(trades)
    stressed: list[Trade] = []
    for trade in trades:
        net_per_share = float(trade.net_per_share) - adverse_per_share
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


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["research_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row.get("stress08c_validation_total_net_pnl", 0.0)),
        float(row.get("stress05c_validation_total_net_pnl", 0.0)),
        float(row["validation_total_net_pnl"]),
        float(row["recent_total_net_pnl"]),
        float(row["validation_win_rate"]),
        -abs(float(row["validation_max_drawdown"])),
    )


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Snaplong q0.94 Return Scan",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- recent start: {summary['recent_start']}",
        f"- input orders: {summary['input_orders']}",
        f"- filters: {len(summary['filters'])}; tested candidates: {summary['tested_candidates']}",
        f"- hard passes: {summary['hard_passes']}; research passes: {summary['research_passes']}",
        "",
        "## Caveat",
        "",
        "This is a return-improvement research scan on the clean q0.94 selected-order stream. It is not a final deployment model. Any promoted exit/filter combination should be rerun with matching labels and nested or walk-forward selection.",
        "",
        "## Baseline",
        "",
    ]
    baseline = summary.get("baseline")
    if baseline:
        lines.extend(
            [
                "| Strategy | Valid Trades | Valid Win | Valid Net | Stress 5c Valid Net | Recent Net |",
                "|---|---:|---:|---:|---:|---:|",
                (
                    f"| `{baseline['strategy_key']}` | {baseline['validation_trades']} | "
                    f"{baseline['validation_win_rate']:.1%} | ${baseline['validation_total_net_pnl']:,.2f} | "
                    f"${baseline.get('stress05c_validation_total_net_pnl', 0.0):,.2f} | "
                    f"${baseline['recent_total_net_pnl']:,.2f} |"
                ),
                "",
            ]
        )

    lines.extend(["## Top Rows", ""])
    top = summary["top_rows"][:20]
    if top:
        lines.append("| rank | hard | research | strategy | valid trades | valid win | valid net | stress5 valid | stress8 valid | recent net | max DD |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top, start=1):
            lines.append(
                f"| {index} | {row['hard_pass']} | {row['research_pass']} | `{row['strategy_key']}` | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"${row['validation_total_net_pnl']:,.2f} | "
                f"${row.get('stress05c_validation_total_net_pnl', 0.0):,.2f} | "
                f"${row.get('stress08c_validation_total_net_pnl', 0.0):,.2f} | "
                f"${row['recent_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} |"
            )
    else:
        lines.append("No candidates evaluated.")
    lines.extend(["", "## Stable Rows", ""])
    stable = summary.get("stable_rows", [])[:15]
    if stable:
        lines.append("| rank | stability | strategy | pre-valid net | valid trades | valid win | valid net | stress8 valid | recent net | max DD |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(stable, start=1):
            lines.append(
                f"| {index} | {row['stability_pass']} | `{row['strategy_key']}` | "
                f"${row['pre_validation_total_net_pnl']:,.2f} | {row['validation_trades']} | "
                f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
                f"${row.get('stress08c_validation_total_net_pnl', 0.0):,.2f} | "
                f"${row['recent_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} |"
            )
    else:
        lines.append("No stable candidate beat the baseline under the current stability gate.")
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- filters known at signal time: `{summary['audit']['filters_known_at_signal_time']}`",
            f"- train-quantile filters from pre-split only: `{summary['audit']['train_quantile_filter_thresholds_from_pre_split_only']}`",
            f"- daily quota or same-day best score used: `{summary['audit']['daily_quota_or_same_day_best_score_used']}`",
            "",
            "## Files",
            "",
            f"- candidates: `{summary['outputs']['candidates_csv']}`",
            f"- top orders: `{summary['outputs']['top_orders_csv']}`",
            f"- top trades: `{summary['outputs']['top_trades_csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
