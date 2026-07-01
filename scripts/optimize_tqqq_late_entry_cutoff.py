from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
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

from nugget.strategy_research import load_rth_sessions  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_entry_cutoff"
DEFAULT_TOUCH_TRADES = (
    ROOT_DIR / "data/research/tqqq_limit_entry_execution/tqqq_limit_close_touch_ttl3_enriched_trades.csv"
)
DEFAULT_THROUGH_TRADES = (
    ROOT_DIR / "data/research/tqqq_limit_entry_execution/tqqq_limit_close_through_0p01_ttl3_enriched_trades.csv"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Test causal late-entry cutoffs for fixed TQQQ limit-entry trades."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--touch-trades", type=Path, default=DEFAULT_TOUCH_TRADES)
    parser.add_argument("--through-trades", type=Path, default=DEFAULT_THROUGH_TRADES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--cutoffs-et", default="none,14:45,15:00,15:05,15:10,15:15,15:20")
    parser.add_argument("--adverse-cents", default="0,0.01,0.02,0.03")
    parser.add_argument("--export-cutoff-et", default="15:15")
    parser.add_argument("--export-adverse", type=float, default=0.03)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    cutoffs = parse_cutoffs(args.cutoffs_et)
    adverse_values = parse_float_csv(args.adverse_cents)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inputs = [
        ("close_touch_ttl3", args.touch_trades),
        ("close_through_0p01_ttl3", args.through_trades),
    ]
    rows: list[dict[str, Any]] = []
    trade_exports: dict[str, list[dict[str, Any]]] = {}
    for entry_case, path in inputs:
        base = read_trades(path)
        for cutoff_label, cutoff_minutes in cutoffs:
            selected = apply_signal_cutoff(base, cutoff_minutes)
            skipped = len(base) - len(selected)
            skipped_recent = count_recent_skips(base, selected, recent_start)
            for adverse in adverse_values:
                trades = recompute_path(
                    selected,
                    args,
                    strategy_suffix=f"signal_cutoff_et={cutoff_label}|all_exit_adv={adverse:.2f}",
                    adverse_per_share=adverse,
                )
                metrics = summarize(trades, split_date, recent_start)
                row = {
                    "entry_case": entry_case,
                    "cutoff_basis": "signal_time_et",
                    "cutoff_et": cutoff_label,
                    "cutoff_minutes_et": cutoff_minutes if cutoff_minutes is not None else "",
                    "adverse_per_share": adverse,
                    "source_trades": len(base),
                    "kept_trades_before_sizing": len(selected),
                    "skipped_trades": skipped,
                    "recent_skipped_trades": skipped_recent,
                    **flatten_metrics(metrics),
                }
                row.update(goal_checks(row))
                rows.append(row)
                export_key = f"{entry_case}|{cutoff_label}|{adverse:.2f}"
                if cutoff_label == args.export_cutoff_et and abs(adverse - args.export_adverse) < 1e-9:
                    trade_exports[export_key] = trades

    rows.sort(key=sort_key, reverse=True)
    summary_path = args.out_dir / "late_entry_cutoff_summary.csv"
    write_rows(summary_path, rows)

    for key, trades in trade_exports.items():
        stem = safe_file_stem(key)
        write_rows(args.out_dir / f"{stem}_trades.csv", trades)

    report_path = args.out_dir / "late_entry_cutoff_report.md"
    write_report(report_path, args, rows, split_date, recent_start)
    summary = {
        "data": str(args.data),
        "touch_trades": str(args.touch_trades),
        "through_trades": str(args.through_trades),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "tested_rows": len(rows),
        "summary_csv": str(summary_path),
        "report": str(report_path),
        "top_rows": rows[:12],
        "exported_trades": {
            key: str(args.out_dir / f"{safe_file_stem(key)}_trades.csv") for key in trade_exports
        },
    }
    (args.out_dir / "late_entry_cutoff_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def read_trades(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(path)
    frame = frame.sort_values(["session_date", "entry_time"]).reset_index(drop=True)
    return frame.to_dict("records")


def apply_signal_cutoff(trades: list[dict[str, Any]], cutoff_minutes: int | None) -> list[dict[str, Any]]:
    if cutoff_minutes is None:
        return list(trades)
    return [row for row in trades if et_minutes(str(row["signal_time"])) <= cutoff_minutes]


def count_recent_skips(base: list[dict[str, Any]], selected: list[dict[str, Any]], recent_start: date) -> int:
    selected_keys = {
        (str(row["session_date"]), int(row["entry_index"]), str(row["entry_time"])) for row in selected
    }
    return sum(
        1
        for row in base
        if date.fromisoformat(str(row["session_date"])) >= recent_start
        and (str(row["session_date"]), int(row["entry_index"]), str(row["entry_time"])) not in selected_keys
    )


def recompute_path(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    strategy_suffix: str,
    adverse_per_share: float,
) -> list[dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    daily_net_by_date: dict[str, float] = defaultdict(float)
    commission_side = float(args.commission_per_share_side)
    commission_per_share = 2 * commission_side
    for row in rows:
        session_date = str(row["session_date"])
        daily_net = daily_net_by_date[session_date]
        if daily_net <= -float(args.daily_loss_limit):
            continue
        entry = float(row["entry"])
        stop = float(row["stop"])
        stop_distance = max(0.0, entry - stop)
        remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net)
        max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
        max_capital_shares = math.floor(equity / max(entry + commission_side, 1e-9))
        shares = max(0, min(max_risk_shares, max_capital_shares))
        if shares <= 0:
            continue
        exit_price = float(row["exit"]) - adverse_per_share
        gross_per_share = exit_price - entry
        net_per_share = gross_per_share - commission_per_share
        net_pnl = net_per_share * shares
        trade = {
            "strategy_key": f"{row['strategy_key']}|{strategy_suffix}",
            "session_date": session_date,
            "motif": row["motif"],
            "side": row["side"],
            "signal_index": int(row["signal_index"]),
            "signal_time": row["signal_time"],
            "signal_time_et": format_et(str(row["signal_time"])),
            "limit_price": round(float(row["limit_price"]), 6),
            "fill_mode": row["fill_mode"],
            "ttl_bars": int(row["ttl_bars"]),
            "fill_wait_minutes": int(row["fill_wait_minutes"]),
            "entry_index": int(row["entry_index"]),
            "exit_index": int(row["exit_index"]),
            "entry_time": row["entry_time"],
            "entry_time_et": format_et(str(row["entry_time"])),
            "exit_time": row["exit_time"],
            "exit_time_et": format_et(str(row["exit_time"])),
            "entry": round(entry, 6),
            "exit": round(exit_price, 6),
            "original_exit": round(float(row["exit"]), 6),
            "exit_adverse_per_share": round(adverse_per_share, 6),
            "stop": round(stop, 6),
            "target": round(float(row["target"]), 6),
            "gross_per_share": round(gross_per_share, 6),
            "commission_per_share": round(commission_per_share, 6),
            "net_per_share": round(net_per_share, 6),
            "shares": shares,
            "notional": round(entry * shares, 2),
            "equity_before": round(equity, 6),
            "equity_after": round(equity + net_pnl, 6),
            "net_pnl": round(net_pnl, 6),
            "outcome": row["outcome"],
            "hold_minutes": int(row["hold_minutes"]),
            "base_entry_index": int(row["base_entry_index"]),
            "anchor": row["anchor"],
            "original_entry": round(float(row["original_entry"]), 6),
            "original_net_pnl": round(float(row["original_net_pnl"]), 6),
            "original_outcome": row["original_outcome"],
        }
        trades.append(trade)
        equity = float(trade["equity_after"])
        daily_net_by_date[session_date] += float(trade["net_pnl"])
    return trades


def summarize(trades: list[dict[str, Any]], split_date: str, recent_start: date) -> dict[str, Any]:
    return {
        "all": summarize_subset(trades),
        "validation": summarize_subset([row for row in trades if str(row["session_date"]) >= split_date]),
        "recent": summarize_subset(
            [row for row in trades if date.fromisoformat(str(row["session_date"])) >= recent_start]
        ),
    }


def summarize_subset(trades: list[dict[str, Any]]) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "total_net_pnl": 0.0,
            "worst_day": 0.0,
            "time_exit_pct": 0.0,
            "profit_factor": 0.0,
            "avg_net_pnl": 0.0,
            "outcomes": {},
        }
    wins = [float(row["net_pnl"]) for row in trades if float(row["net_pnl"]) > 0]
    losses = [float(row["net_pnl"]) for row in trades if float(row["net_pnl"]) <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = -sum(losses) / len(losses) if losses else 0.0
    daily: dict[str, float] = defaultdict(float)
    outcomes = Counter(str(row["outcome"]) for row in trades)
    for row in trades:
        daily[str(row["session_date"])] += float(row["net_pnl"])
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "payoff_ratio": avg_win / avg_loss if avg_loss else (999999.0 if wins else 0.0),
        "total_net_pnl": sum(float(row["net_pnl"]) for row in trades),
        "worst_day": min([0.0, *daily.values()]) if daily else 0.0,
        "time_exit_pct": outcomes.get("time_exit", 0) / len(trades),
        "profit_factor": sum(wins) / (-sum(losses)) if losses else (999999.0 if wins else 0.0),
        "avg_net_pnl": sum(float(row["net_pnl"]) for row in trades) / len(trades),
        "outcomes": dict(outcomes),
    }


def flatten_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for scope, subset in metrics.items():
        for key, value in subset.items():
            if key == "outcomes":
                row[f"{scope}_outcomes"] = json.dumps(value, sort_keys=True)
            else:
                row[f"{scope}_{key}"] = value
    return row


def goal_checks(row: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "pass_all_win": float(row.get("all_win_rate", 0.0)) >= 0.60,
        "pass_all_payoff": float(row.get("all_payoff_ratio", 0.0)) > 1.0,
        "pass_all_pnl": float(row.get("all_total_net_pnl", 0.0)) > 0.0,
        "pass_all_worst_day": float(row.get("all_worst_day", 0.0)) >= -490.0,
        "pass_all_time_exit": float(row.get("all_time_exit_pct", 0.0)) < 0.20,
        "pass_validation_win": float(row.get("validation_win_rate", 0.0)) >= 0.60,
        "pass_validation_payoff": float(row.get("validation_payoff_ratio", 0.0)) > 1.0,
        "pass_validation_pnl": float(row.get("validation_total_net_pnl", 0.0)) > 0.0,
        "pass_validation_worst_day": float(row.get("validation_worst_day", 0.0)) >= -490.0,
        "pass_recent_win": float(row.get("recent_win_rate", 0.0)) >= 0.60,
        "pass_recent_payoff": float(row.get("recent_payoff_ratio", 0.0)) > 1.0,
        "pass_recent_pnl": float(row.get("recent_total_net_pnl", 0.0)) > 0.0,
        "pass_recent_worst_day": float(row.get("recent_worst_day", 0.0)) >= -490.0,
    }
    return {**checks, "goal_shape_pass": all(checks.values())}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["entry_case"],
        bool(row.get("goal_shape_pass", False)),
        -float(row.get("adverse_per_share", 0.0)),
        -int(row.get("skipped_trades", 0)),
        float(row.get("all_total_net_pnl", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
    )


def write_report(
    path: Path,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    split_date: str,
    recent_start: date,
) -> None:
    key_rows = [
        row
        for row in rows
        if row["cutoff_et"] in {"none", "15:05", "15:10", "15:15", "15:20"}
        and float(row["adverse_per_share"]) in {0.0, 0.01, 0.03}
    ]
    key_rows.sort(key=lambda row: (row["entry_case"], float(row["adverse_per_share"]), str(row["cutoff_et"])))
    passing_3c = [
        row
        for row in rows
        if abs(float(row["adverse_per_share"]) - 0.03) < 1e-9 and bool(row["goal_shape_pass"])
    ]
    passing_3c.sort(
        key=lambda row: (
            row["entry_case"],
            -int(row["skipped_trades"]),
            float(row["all_total_net_pnl"]),
        ),
        reverse=True,
    )
    current_reference_rows = [
        row
        for row in rows
        if row["cutoff_et"] == "15:15" and abs(float(row["adverse_per_share"]) - 0.03) < 1e-9
    ]
    current_reference_rows.sort(key=lambda row: str(row["entry_case"]), reverse=True)
    current_reference_bullets = [format_current_reference_row(row) for row in current_reference_rows]
    lines = [
        "# TQQQ Late Entry Cutoff Probe",
        "",
        f"- touch trades: `{args.touch_trades}`",
        f"- through trades: `{args.through_trades}`",
        f"- split date: {split_date}",
        f"- recent start: {recent_start.isoformat()}",
        "- cutoff basis: signal time in America/New_York, before placing the limit order",
        "- stress: all exits are marked worse by the listed dollars/share",
        "",
        "## Key Rows",
        "",
        "| entry case | cutoff ET | adverse | skipped | recent skipped | all trades | all win | payoff | all net | validation net | recent trades | recent win | recent net | time_exit | pass |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in key_rows:
        lines.append(
            "| "
            f"{row['entry_case']} | "
            f"{row['cutoff_et']} | "
            f"${float(row['adverse_per_share']):.2f} | "
            f"{int(row['skipped_trades'])} | "
            f"{int(row['recent_skipped_trades'])} | "
            f"{int(row['all_trades'])} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"{float(row['all_payoff_ratio']):.2f} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{int(row['recent_trades'])} | "
            f"{float(row['recent_win_rate']):.1%} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"{float(row['all_time_exit_pct']):.1%} | "
            f"{'pass' if row['goal_shape_pass'] else 'fail'} |"
        )
    lines.extend(
        [
            "",
            "## Passing 3c Exit Stress Rows",
            "",
            "| entry case | cutoff ET | skipped | recent skipped | all net | validation net | recent win | recent net | pass |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in passing_3c[:12]:
        lines.append(
            "| "
            f"{row['entry_case']} | "
            f"{row['cutoff_et']} | "
            f"{int(row['skipped_trades'])} | "
            f"{int(row['recent_skipped_trades'])} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{float(row['recent_win_rate']):.1%} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"{'pass' if row['goal_shape_pass'] else 'fail'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The cutoff is causal: a signal after the cutoff would not place a limit order.",
            "- This specifically tests whether late-day forced exits are a structural execution risk.",
            "- It does not retrain the model and does not reselect signals after skips.",
            "",
            "## Current Reference",
            "",
            "The cleanest next reference is `signal_time <= 15:15 ET`.",
            "",
            *current_reference_bullets,
            "",
            "The cutoff removes the 2026-06-16 15:16 ET signal that filled at 15:17 ET and was forced out at 15:55 ET with only $0.005/share net before stress. `15:20 ET` keeps too much tail exposure and still fails the recent-window win-rate check under 1c/3c all-exit stress.",
            "",
            "No-stress review artifacts:",
            "",
            "- touch trades: `data/research/tqqq_limit_entry_cutoff/close_touch_ttl3_1515_0p00_trades.csv`",
            "- touch daily PnL chart: `data/research/tqqq_limit_entry_cutoff/tqqq_touch_1515_cutoff_recent_30d_daily_pnl.svg`",
            "- touch K-line review: `data/research/tqqq_limit_entry_cutoff/tqqq_touch_1515_cutoff_recent_30d_trade_review.html`",
            "- through trades: `data/research/tqqq_limit_entry_cutoff/close_through_0p01_ttl3_1515_0p00_trades.csv`",
            "- through daily PnL chart: `data/research/tqqq_limit_entry_cutoff/tqqq_through_1515_cutoff_recent_30d_daily_pnl.svg`",
            "- through K-line review: `data/research/tqqq_limit_entry_cutoff/tqqq_through_1515_cutoff_recent_30d_trade_review.html`",
            "",
            "3c-stressed review artifacts:",
            "",
            "- touch stressed trades: `data/research/tqqq_limit_entry_cutoff/close_touch_ttl3_1515_0p03_trades.csv`",
            "- touch daily PnL chart: `data/research/tqqq_limit_entry_cutoff/tqqq_touch_1515_cutoff_exit3c_recent_30d_daily_pnl.svg`",
            "- touch K-line review: `data/research/tqqq_limit_entry_cutoff/tqqq_touch_1515_cutoff_exit3c_recent_30d_trade_review.html`",
            "- through stressed trades: `data/research/tqqq_limit_entry_cutoff/close_through_0p01_ttl3_1515_0p03_trades.csv`",
            "- through daily PnL chart: `data/research/tqqq_limit_entry_cutoff/tqqq_through_1515_cutoff_exit3c_recent_30d_daily_pnl.svg`",
            "- through K-line review: `data/research/tqqq_limit_entry_cutoff/tqqq_through_1515_cutoff_exit3c_recent_30d_trade_review.html`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def format_current_reference_row(row: dict[str, Any]) -> str:
    entry_label = {
        "close_touch_ttl3": "close|touch|ttl3",
        "close_through_0p01_ttl3": "close|through_0.01|ttl3",
    }.get(str(row["entry_case"]), str(row["entry_case"]))
    return (
        f"- `{entry_label} + cutoff {row['cutoff_et']} + all exits "
        f"-${float(row['adverse_per_share']):.2f}/share`: "
        f"{int(row['all_trades'])} trades, "
        f"{float(row['all_win_rate']):.1%} all win, "
        f"{float(row['all_payoff_ratio']):.2f} payoff, "
        f"${float(row['all_total_net_pnl']):,.2f} all net PnL, "
        f"{int(row['recent_trades'])} recent trades, "
        f"{float(row['recent_win_rate']):.1%} recent win, "
        f"${float(row['recent_total_net_pnl']):,.2f} recent net PnL."
    )


def parse_cutoffs(value: str) -> list[tuple[str, int | None]]:
    cutoffs: list[tuple[str, int | None]] = []
    for item in value.split(","):
        label = item.strip()
        if not label:
            continue
        if label.lower() == "none":
            cutoffs.append(("none", None))
        else:
            cutoffs.append((label, hhmm_to_minutes(label)))
    return cutoffs


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def hhmm_to_minutes(value: str) -> int:
    hour, minute = value.split(":", maxsplit=1)
    return int(hour) * 60 + int(minute)


def et_minutes(timestamp: str) -> int:
    parsed = pd.Timestamp(timestamp)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    return int(parsed.tz_convert("America/New_York").hour) * 60 + int(
        parsed.tz_convert("America/New_York").minute
    )


def format_et(timestamp: str) -> str:
    parsed = pd.Timestamp(timestamp)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    return parsed.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M")


def safe_file_stem(value: str) -> str:
    return (
        value.replace("|", "_")
        .replace(".", "p")
        .replace("-", "m")
        .replace("/", "_")
        .replace(":", "")
    )


if __name__ == "__main__":
    raise SystemExit(main())
