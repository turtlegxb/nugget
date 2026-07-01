from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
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

from nugget.strategy_research import Trade, load_rth_sessions, summarize_trades  # noqa: E402
from mine_scalp_idea_lab import apply_base_filter, group_signals  # noqa: E402
from mine_scalp_motifs import daily_pnl, split_sessions_by_date  # noqa: E402
from stress_scalp_execution import (  # noqa: E402
    backtest_execution_scenario,
    execution_scenarios,
    scenario_row,
    write_rows,
    write_stress_trades,
)


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_SIGNALS = ROOT_DIR / "data/research/scalp_idea_lab/mnq_scalp_idea_signals.csv"
DEFAULT_CANDIDATES = ROOT_DIR / "data/research/scalp_idea_lab/mnq_scalp_idea_candidates.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_idea_execution_stress"
SPLIT_AT = "2026-01-01"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stress test a selected MNQ scalp idea-lab candidate."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--filter-key")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--realized-daily-loss-limit", type=float, default=0.0)
    parser.add_argument("--max-trades-per-day", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidate = load_candidate(args.candidates, args.filter_key)
    signals = pd.read_csv(args.signals)
    selected = apply_base_filter(signals, candidate)
    grouped = group_signals(selected)

    rows: list[dict[str, Any]] = []
    monthly_rows: list[dict[str, Any]] = []
    scenario_trades: dict[str, list[Trade]] = {}
    for scenario in execution_scenarios():
        trades = backtest_execution_scenario(
            grouped,
            sessions,
            candidate,
            scenario,
            max_daily_floating_loss=args.max_daily_floating_loss,
            realized_daily_loss_limit=args.realized_daily_loss_limit,
            max_trades_per_day=args.max_trades_per_day,
        )
        scenario_trades[scenario["name"]] = trades
        rows.append(scenario_row(scenario, trades, split_date, recent_start))
        monthly_rows.extend(monthly_breakdown(scenario["name"], trades))

    rows.sort(
        key=lambda row: (
            row["entry_delay_bars"],
            row["slippage_ticks_per_side"],
            row["no_same_bar_exit"],
            row["stop_gap_to_open"],
        )
    )
    metrics_path = args.out_dir / "mnq_scalp_idea_execution_stress.csv"
    write_rows(metrics_path, rows)

    trades_path = args.out_dir / "mnq_scalp_idea_execution_stress_trades.csv"
    write_stress_trades(trades_path, scenario_trades)

    monthly_path = args.out_dir / "mnq_scalp_idea_execution_stress_monthly.csv"
    write_dict_rows(monthly_path, monthly_rows)

    summary = {
        "data": str(args.data),
        "signals": str(args.signals),
        "candidates": str(args.candidates),
        "filter_key": candidate["filter_key"],
        "selected_signals": len(selected),
        "sessions": len(sessions),
        "split_date": split_date,
        "max_daily_floating_loss": args.max_daily_floating_loss,
        "realized_daily_loss_limit": args.realized_daily_loss_limit,
        "max_trades_per_day": args.max_trades_per_day,
        "candidate": candidate_summary(candidate),
        "output_files": {
            "metrics": str(metrics_path),
            "trades": str(trades_path),
            "monthly": str(monthly_path),
            "report": str(args.out_dir / "mnq_scalp_idea_execution_stress_report.md"),
        },
        "baseline": next((row for row in rows if row["scenario"] == "baseline"), None),
        "one_tick": next((row for row in rows if row["scenario"] == "1tick_per_side"), None),
        "two_tick": next((row for row in rows if row["scenario"] == "2tick_per_side"), None),
        "no_same_bar": next((row for row in rows if row["scenario"] == "no_same_bar_exit"), None),
        "delay_1bar_1tick": next(
            (row for row in rows if row["scenario"] == "delay_1bar_1tick"),
            None,
        ),
        "full_conservative": next(
            (row for row in rows if row["scenario"] == "full_conservative"),
            None,
        ),
        "scenarios": rows,
    }
    summary_path = args.out_dir / "mnq_scalp_idea_execution_stress_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n")
    write_report(args.out_dir / "mnq_scalp_idea_execution_stress_report.md", summary, rows, monthly_rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_candidate(path: Path, filter_key: str | None) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if filter_key:
        matches = frame[frame["filter_key"] == filter_key]
        if matches.empty:
            raise ValueError(f"filter_key not found in {path}: {filter_key}")
        return matches.iloc[0].to_dict()
    eligible = frame[
        (frame["stress_passes_target"] == True)  # noqa: E712
        & (frame["stress_recent_total_net_pnl"] > 0)
        & (frame["stress_all_trades"] >= 300)
        & (frame["stress_validation_trades"] >= 80)
    ].copy()
    if eligible.empty:
        eligible = frame.copy()
    eligible = eligible.sort_values(
        [
            "stress_recent_total_net_pnl",
            "stress_all_avg_net_pnl",
            "stress_validation_win_rate",
            "stress_all_win_rate",
        ],
        ascending=False,
    )
    return eligible.iloc[0].to_dict()


def monthly_breakdown(scenario: str, trades: list[Trade]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Trade]] = defaultdict(list)
    for trade in trades:
        grouped[trade.session_date[:7]].append(trade)
    rows = []
    for month, month_trades in sorted(grouped.items()):
        metrics = summarize_trades(month_trades)
        rows.append(
            {
                "scenario": scenario,
                "month": month,
                "trades": metrics["trades"],
                "win_rate": metrics["win_rate"],
                "avg_net_pnl": metrics["avg_net_pnl"],
                "total_net_pnl": metrics["total_net_pnl"],
                "max_drawdown": metrics["max_drawdown"],
            }
        )
    return rows


def candidate_summary(candidate: dict[str, Any]) -> dict[str, Any]:
    names = (
        "motif",
        "side",
        "variant",
        "window_name",
        "feature_name",
        "target_points",
        "stop_points",
        "max_hold_minutes",
        "stress_all_trades",
        "stress_all_win_rate",
        "stress_all_avg_net_pnl",
        "stress_validation_trades",
        "stress_validation_win_rate",
        "stress_validation_avg_net_pnl",
        "stress_recent_trades",
        "stress_recent_total_net_pnl",
    )
    return {name: to_native(candidate.get(name)) for name in names if name in candidate}


def write_dict_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(to_native(row) for row in rows)


def write_report(
    path: Path,
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    monthly_rows: list[dict[str, Any]],
) -> None:
    baseline = row_by_scenario(rows, "baseline")
    one_tick = row_by_scenario(rows, "1tick_per_side")
    two_tick = row_by_scenario(rows, "2tick_per_side")
    no_same_bar = row_by_scenario(rows, "no_same_bar_exit")
    delay_1bar_1tick = row_by_scenario(rows, "delay_1bar_1tick")
    full_conservative = row_by_scenario(rows, "full_conservative")
    one_tick_months = [row for row in monthly_rows if row["scenario"] == "1tick_per_side"]
    lines = [
        "# MNQ Scalp Idea Execution Stress Report",
        "",
        "## Conclusion",
        "",
        conclusion_line(one_tick, two_tick, no_same_bar, delay_1bar_1tick, full_conservative),
        "",
        "This report takes the best recent-positive idea-lab candidate and replays the same signal under harsher execution assumptions. The fill price, target, stop, and exit price all move against the trade when slippage is charged.",
        "",
        "## Candidate",
        "",
        f"- Filter: `{summary['filter_key']}`",
        f"- Selected signals before path gating: {summary['selected_signals']}",
        f"- Max daily floating-loss barrier: `${summary['max_daily_floating_loss']:.2f}`",
        "",
        "## Scenario Metrics",
        "",
        format_row("Baseline", baseline),
        format_row("No same-bar exit", no_same_bar),
        format_row("Repriced one tick/side", one_tick),
        format_row("Repriced two ticks/side", two_tick),
        format_row("One-bar delay plus one tick/side", delay_1bar_1tick),
        format_row("Full conservative", full_conservative),
        "",
        "## One-Tick Monthly Stability",
        "",
    ]
    lines.extend(format_monthly_rows(one_tick_months))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is not a pricing problem; it is a manufacturing problem. A candidate can pass full-sample execution stress and still be fragile if the recent window deteriorates under delayed or conservative fills.",
            "",
            "What can break: queue position, same-minute target/stop order, delayed entry after the signal bar, and clustered signals. Where hidden convexity lives: the bracket exit and daily loss cap are stopping-time rules; a few bad bars can dominate many small wins.",
            "",
            "## Artifacts",
            "",
            f"- Metrics: `{summary['output_files']['metrics']}`",
            f"- Scenario trades: `{summary['output_files']['trades']}`",
            f"- Monthly stability: `{summary['output_files']['monthly']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion_line(
    one_tick: dict[str, Any] | None,
    two_tick: dict[str, Any] | None,
    no_same_bar: dict[str, Any] | None,
    delay_1bar_1tick: dict[str, Any] | None,
    full_conservative: dict[str, Any] | None,
) -> str:
    if not one_tick:
        return "No one-tick scenario was produced, so the candidate could not be judged."
    parts = [
        f"The idea-lab candidate has a one-tick stressed baseline of {one_tick['all_trades']} trades, "
        f"{one_tick['all_win_rate']:.2%} win rate, and `${one_tick['all_avg_net_pnl']:.2f}` average net/trade."
    ]
    if two_tick:
        parts.append(
            f"At two ticks per side it is {'still formal' if two_tick['passes_formal_60'] else 'not formal'} "
            f"with {two_tick['all_win_rate']:.2%} win and `${two_tick['all_avg_net_pnl']:.2f}` average."
        )
    if no_same_bar:
        parts.append(
            f"Removing same-bar exits gives {no_same_bar['all_win_rate']:.2%} win and "
            f"`${no_same_bar['all_avg_net_pnl']:.2f}` average."
        )
    if delay_1bar_1tick:
        parts.append(
            f"A one-bar delay plus one tick drops to {delay_1bar_1tick['all_win_rate']:.2%} win and "
            f"`${delay_1bar_1tick['all_avg_net_pnl']:.2f}` average."
        )
    if full_conservative:
        parts.append(
            f"The full conservative case is {full_conservative['all_win_rate']:.2%} win and "
            f"`${full_conservative['all_avg_net_pnl']:.2f}` average."
        )
    return " ".join(parts)


def format_row(label: str, row: dict[str, Any] | None) -> str:
    if row is None:
        return f"- {label}: none"
    formal = "pass" if row["passes_formal_60"] else "fail"
    return (
        f"- {label}: {formal}, trades={row['all_trades']}, "
        f"win={row['all_win_rate']:.4f}, avg=${row['all_avg_net_pnl']:.2f}, "
        f"valid={row['validation_trades']}/{row['validation_win_rate']:.4f}/"
        f"${row['validation_avg_net_pnl']:.2f}, recent={row['recent_trades']}/"
        f"{row['recent_win_rate']:.4f}/${row['recent_total_net_pnl']:.2f}, "
        f"dd=${row['all_max_drawdown']:.2f}, target/stop/time="
        f"{row['target_exits']}/{row['stop_exits']}/{row['time_exits']}"
    )


def format_monthly_rows(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["- None"]
    return [
        f"- {row['month']}: trades={row['trades']}, win={row['win_rate']:.4f}, "
        f"avg=${row['avg_net_pnl']:.2f}, total=${row['total_net_pnl']:.2f}, "
        f"dd=${row['max_drawdown']:.2f}"
        for row in rows
    ]


def row_by_scenario(rows: list[dict[str, Any]], scenario: str) -> dict[str, Any] | None:
    return next((row for row in rows if row["scenario"] == scenario), None)


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
