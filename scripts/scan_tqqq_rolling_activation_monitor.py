from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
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
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    replay_orders,
    safe_name,
    simulate_order,
    summarize_scopes,
)


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_CANDIDATE_DIR = (
    ROOT_DIR
    / "data/research/tqqq_extended_activation_filter_selected_candidates_polygon_refresh_20260627_v1"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_rolling_activation_monitor_polygon_refresh_20260627_v1"
DEFAULT_LABELS = "priorafter_lowtime_q20,uvxy_priorafter_upbar_q20,spy_pre30_range_not_high_q80"


@dataclass(frozen=True)
class MonitorSpec:
    window: int
    min_history: int
    criterion: str
    warmup_action: str

    @property
    def key(self) -> str:
        return (
            f"w{self.window}_min{self.min_history}_"
            f"{self.criterion}_warmup{self.warmup_action}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay TQQQ activation candidates with a causal rolling paper-performance monitor. "
            "Current orders can only see shadow trades that exited before the current signal time."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--entry-participation-pct", type=float, default=100.0)
    parser.add_argument("--min-fill-fraction", type=float, default=1.0)
    parser.add_argument("--exit-adverse-cents", type=float, default=3.0)
    parser.add_argument("--windows", default="5,8,10,12,16")
    parser.add_argument("--criteria", default="sum_gt_0,sum_gt_0_win_ge_50,sum_gt_0_win_ge_60,avg_gt_2c")
    parser.add_argument("--warmup-actions", default="block,allow")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=35)
    parser.add_argument("--write-top-trade-files", type=int, default=12)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scenario = FillScenario(
        fill_through_cents=float(args.fill_through_cents),
        entry_participation_pct=float(args.entry_participation_pct),
        min_fill_fraction=float(args.min_fill_fraction),
        exit_adverse_cents=float(args.exit_adverse_cents),
    )
    labels = [item.strip() for item in args.labels.split(",") if item.strip()]
    specs = build_monitor_specs(args)

    rows: list[dict[str, Any]] = []
    top_trades: dict[str, list[dict[str, Any]]] = {}
    shadow_paths: dict[str, str] = {}
    for label in labels:
        orders_path = args.candidate_dir / f"{label}_orders.csv"
        if not orders_path.exists():
            raise FileNotFoundError(orders_path)
        orders = load_orders(orders_path)
        shadow_trades, shadow_audit = replay_orders(orders, sessions, args, scenario)
        shadow_trades = enrich_monitor_trades(shadow_trades, f"{label}|shadow|{scenario.key}")
        shadow_path = args.out_dir / f"{label}_shadow_trades.csv"
        write_rows(shadow_path, shadow_trades)
        shadow_paths[label] = str(shadow_path)

        for spec in specs:
            trades, audit = replay_with_monitor(
                orders=orders,
                sessions=sessions,
                args=args,
                scenario=scenario,
                shadow_trades=shadow_trades,
                label=label,
                spec=spec,
            )
            metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
            row = {
                "label": label,
                "monitor_key": spec.key,
                "window": spec.window,
                "min_history": spec.min_history,
                "criterion": spec.criterion,
                "warmup_action": spec.warmup_action,
                "scenario_key": scenario.key,
                "source_orders": int(len(orders)),
                "shadow_trades": int(len(shadow_trades)),
                "shadow_total_net_pnl": round(sum(float(item["net_pnl"]) for item in shadow_trades), 6),
                **prefix_keys(shadow_audit, "shadow_"),
                **audit,
                **flatten_metrics(metrics),
            }
            row["monitor_pass"] = monitor_pass(row, args)
            rows.append(row)
            if row["monitor_pass"] or len(top_trades) < int(args.write_top_trade_files):
                top_trades[f"{label}|{spec.key}"] = trades

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "rolling_activation_monitor_summary.csv"
    summary_json = args.out_dir / "rolling_activation_monitor_summary.json"
    report_path = args.out_dir / "rolling_activation_monitor_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = f"{row['label']}|{row['monitor_key']}"
        if key not in top_trades:
            orders = load_orders(args.candidate_dir / f"{row['label']}_orders.csv")
            shadow = pd.read_csv(args.out_dir / f"{row['label']}_shadow_trades.csv").to_dict("records")
            spec = MonitorSpec(
                window=int(row["window"]),
                min_history=int(row["min_history"]),
                criterion=str(row["criterion"]),
                warmup_action=str(row["warmup_action"]),
            )
            top_trades[key] = replay_with_monitor(
                orders=orders,
                sessions=sessions,
                args=args,
                scenario=scenario,
                shadow_trades=shadow,
                label=str(row["label"]),
                spec=spec,
            )[0]
        path = args.out_dir / f"{safe_name(key)}_trades.csv"
        write_rows(path, top_trades[key])
        trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "candidate_dir": str(args.candidate_dir),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "scenario": {
            "fill_through_cents": scenario.fill_through_cents,
            "entry_participation_pct": scenario.entry_participation_pct,
            "min_fill_fraction": scenario.min_fill_fraction,
            "exit_adverse_cents": scenario.exit_adverse_cents,
        },
        "labels": labels,
        "monitor_specs": len(specs),
        "rows": len(rows),
        "monitor_passes": sum(1 for row in rows if row["monitor_pass"]),
        "audit": {
            "current_signal_uses_only_shadow_trades_exited_before_signal": True,
            "shadow_account_replays_candidate_orders_without_monitor": True,
            "actual_account_replays_chronologically_with_monitor": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "top_rows": rows[:30],
        "shadow_trade_files": shadow_paths,
        "trade_files": trade_files,
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["signal_time"])
    frame["session_date"] = frame["session_date"].astype(str)
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def build_monitor_specs(args: argparse.Namespace) -> list[MonitorSpec]:
    specs = []
    windows = parse_int_csv(args.windows)
    criteria = [item.strip() for item in args.criteria.split(",") if item.strip()]
    warmup_actions = [item.strip() for item in args.warmup_actions.split(",") if item.strip()]
    for window in windows:
        for criterion in criteria:
            for warmup_action in warmup_actions:
                if warmup_action not in {"block", "allow"}:
                    raise ValueError(f"Unsupported warmup action: {warmup_action}")
                specs.append(MonitorSpec(window=window, min_history=window, criterion=criterion, warmup_action=warmup_action))
    return specs


def replay_with_monitor(
    *,
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
    scenario: FillScenario,
    shadow_trades: list[dict[str, Any]],
    label: str,
    spec: MonitorSpec,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    shadow_sorted = sorted(shadow_trades, key=lambda row: timestamp_value(row.get("exit_time", "")))
    eligible_shadow: list[dict[str, Any]] = []
    shadow_index = 0
    equity = float(args.initial_capital)
    attempted = 0
    monitor_allowed = 0
    monitor_blocked = 0
    warmup_allowed = 0
    warmup_blocked = 0
    filled_orders = 0
    missed_no_touch = 0
    missed_after_touch = 0
    skipped_liquidity = 0
    blocked_overlap = 0
    partial_fills = 0
    desired_total = 0
    filled_total = 0
    fill_volume_total = 0.0
    trade_through_fills = 0

    for session_date, group in orders.groupby("session_date", sort=True):
        if session_date not in sessions:
            continue
        session = sessions[session_date]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        for order in group.to_dict("records"):
            if daily_count >= int(args.max_trades_per_day) or daily_net <= -float(args.daily_loss_limit):
                break
            attempted += 1
            signal_time = timestamp_value(order.get("signal_time", ""))
            while shadow_index < len(shadow_sorted) and timestamp_value(shadow_sorted[shadow_index].get("exit_time", "")) < signal_time:
                eligible_shadow.append(shadow_sorted[shadow_index])
                shadow_index += 1

            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                blocked_overlap += 1
                continue

            decision = monitor_decision(eligible_shadow, spec)
            if decision["warmup"] and decision["allowed"]:
                warmup_allowed += 1
            elif decision["warmup"]:
                warmup_blocked += 1
            if not decision["allowed"]:
                monitor_blocked += 1
                continue
            monitor_allowed += 1

            result = simulate_order(session, order, args, scenario, equity, daily_net, rng=None)
            if result["status"] == "missed_no_touch":
                missed_no_touch += 1
                continue
            if result["status"] == "missed_after_touch":
                missed_after_touch += 1
                continue
            if result["status"] == "skipped_liquidity":
                skipped_liquidity += 1
                desired_total += int(result["desired_shares"])
                filled_total += int(result["filled_shares"])
                fill_volume_total += float(result["fill_bar_volume"])
                continue
            trade = dict(result["trade"])
            trade["strategy_key"] = f"{label}|monitor|{spec.key}|{scenario.key}"
            trade["monitor_key"] = spec.key
            trade["monitor_window"] = spec.window
            trade["monitor_min_history"] = spec.min_history
            trade["monitor_criterion"] = spec.criterion
            trade["monitor_warmup_action"] = spec.warmup_action
            trade["monitor_history_count"] = decision["history_count"]
            trade["monitor_history_net_per_share_sum"] = decision["sum_net_per_share"]
            trade["monitor_history_avg_net_per_share"] = decision["avg_net_per_share"]
            trade["monitor_history_win_rate"] = decision["win_rate"]
            trade = enrich_monitor_trade(trade)
            filled_orders += 1
            desired_total += int(trade["desired_shares"])
            filled_total += int(trade["shares"])
            fill_volume_total += float(trade["fill_bar_volume"])
            if int(trade["shares"]) < int(trade["desired_shares"]):
                partial_fills += 1
            trade_through_fills += 1
            trades.append(trade)
            equity = float(trade["equity_after"])
            daily_net += float(trade["net_pnl"])
            daily_count += 1
            last_exit = int(trade["exit_index"])

    avg_fill_fraction = filled_total / desired_total if desired_total else 0.0
    avg_participation_used = filled_total / fill_volume_total if fill_volume_total else 0.0
    return trades, {
        "attempted_orders": attempted,
        "monitor_allowed_orders": monitor_allowed,
        "monitor_blocked_orders": monitor_blocked,
        "warmup_allowed_orders": warmup_allowed,
        "warmup_blocked_orders": warmup_blocked,
        "filled_orders": filled_orders,
        "trade_through_fill_orders": trade_through_fills,
        "missed_no_touch_orders": missed_no_touch,
        "missed_after_touch_orders": missed_after_touch,
        "skipped_liquidity_orders": skipped_liquidity,
        "blocked_overlap_orders": blocked_overlap,
        "partial_fill_orders": partial_fills,
        "desired_shares_total": desired_total,
        "filled_shares_total": filled_total,
        "avg_fill_fraction": round(avg_fill_fraction, 6),
        "avg_fill_bar_participation_used": round(avg_participation_used, 6),
    }


def monitor_decision(history: list[dict[str, Any]], spec: MonitorSpec) -> dict[str, Any]:
    recent = history[-spec.window :]
    warmup = len(recent) < spec.min_history
    if warmup:
        allowed = spec.warmup_action == "allow"
        return monitor_stats(recent, allowed=allowed, warmup=True)
    stats = monitor_stats(recent, allowed=False, warmup=False)
    if spec.criterion == "sum_gt_0":
        allowed = stats["sum_net_per_share"] > 0.0
    elif spec.criterion == "sum_gt_0_win_ge_50":
        allowed = stats["sum_net_per_share"] > 0.0 and stats["win_rate"] >= 0.50
    elif spec.criterion == "sum_gt_0_win_ge_60":
        allowed = stats["sum_net_per_share"] > 0.0 and stats["win_rate"] >= 0.60
    elif spec.criterion == "avg_gt_2c":
        allowed = stats["avg_net_per_share"] > 0.02
    else:
        raise ValueError(f"Unsupported criterion: {spec.criterion}")
    stats["allowed"] = allowed
    return stats


def monitor_stats(history: list[dict[str, Any]], *, allowed: bool, warmup: bool) -> dict[str, Any]:
    values = [float(row.get("net_per_share", 0.0)) for row in history]
    wins = [value for value in values if value > 0.0]
    return {
        "allowed": allowed,
        "warmup": warmup,
        "history_count": len(values),
        "sum_net_per_share": round(sum(values), 6),
        "avg_net_per_share": round(sum(values) / len(values), 6) if values else 0.0,
        "win_rate": round(len(wins) / len(values), 6) if values else 0.0,
    }


def enrich_monitor_trades(trades: list[dict[str, Any]], strategy_key: str) -> list[dict[str, Any]]:
    return [enrich_monitor_trade({**trade, "strategy_key": strategy_key}) for trade in trades]


def enrich_monitor_trade(trade: dict[str, Any]) -> dict[str, Any]:
    trade["limit_price"] = trade["entry"]
    trade["fill_mode"] = trade.get("fill_reason", "trade_through")
    trade["ttl_bars"] = trade.get("entry_timeout_bars", "")
    trade["fill_wait_minutes"] = int(trade["entry_index"]) - int(trade["signal_index"])
    trade["points"] = trade["net_per_share"]
    return trade


def timestamp_value(value: Any) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp):
        return value
    return pd.Timestamp(value)


def prefix_keys(row: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}{key}": value for key, value in row.items()}


def monitor_pass(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(row["validation_trades"]) >= int(args.min_validation_trades)
        and float(row["validation_win_rate"]) >= float(args.target_win_rate)
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(row["all_win_rate"]) >= float(args.target_win_rate)
        and float(row["all_total_net_pnl"]) > 0.0
        and float(row["recent_total_net_pnl"]) > 0.0
    )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["monitor_pass"]),
        int(row["validation_trades"]) >= 35,
        float(row["all_win_rate"]),
        float(row["all_total_net_pnl"]),
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        float(row["recent_total_net_pnl"]),
        -abs(float(row["validation_max_drawdown"])),
    )


def parse_int_csv(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Rolling Activation Monitor",
        "",
        "## Summary",
        "",
        f"- split date: `{summary['split_date']}`; recent start: `{summary['recent_start']}`",
        f"- labels: {', '.join(f'`{label}`' for label in summary['labels'])}",
        f"- monitor specs: {summary['monitor_specs']}; rows: {summary['rows']}; monitor passes: {summary['monitor_passes']}",
        f"- scenario: fill-through {summary['scenario']['fill_through_cents']}c, participation {summary['scenario']['entry_participation_pct']}%, min fill {summary['scenario']['min_fill_fraction']}, exit adverse {summary['scenario']['exit_adverse_cents']}c",
        "",
        "## Top Rows",
        "",
        "| rank | pass | label | monitor | all trades | all win | all net | valid trades | valid win | valid net | recent net | blocked |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary["top_rows"][:25], start=1):
        lines.append(
            f"| {idx} | {row['monitor_pass']} | `{row['label']}` | `{row['monitor_key']}` | "
            f"{row['all_trades']} | {row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | {row['monitor_blocked_orders']} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- The monitor reads only shadow trades whose `exit_time` is before the current order's `signal_time`.",
            "- Shadow trades are generated by replaying the candidate order stream without the monitor, using the same execution scenario.",
            "- Actual trades are replayed chronologically with one account, daily loss stop, and no intraday best-score selection.",
            "- Warmup behavior is explicit in the monitor key: `warmupblock` starts paper-only until enough history exists; `warmupallow` trades during warmup.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
