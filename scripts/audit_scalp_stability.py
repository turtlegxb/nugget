from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.strategy_research import (  # noqa: E402
    StrategyParams,
    Trade,
    backtest_strategy,
    load_rth_sessions,
    summarize_trades,
    write_trades_csv,
)


DEFAULT_SUMMARY = (
    ROOT_DIR / "data/research/scalp_seed_cap300_single_wr60/mnq_strategy_search_summary.json"
)
DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT = ROOT_DIR / "data/research/scalp_seed_cap300_single_wr60/mnq_scalp_stability_audit.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit scalp candidates for stability and concentration.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--source", choices=("candidates", "top_by_validation"), default="candidates")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument("--min-all-trades", type=int, default=500)
    parser.add_argument("--min-validation-trades", type=int, default=150)
    parser.add_argument("--min-recent-trades", type=int, default=20)
    parser.add_argument("--min-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-win-rate", type=float, default=0.58)
    parser.add_argument("--min-avg-net", type=float, default=0.0)
    parser.add_argument("--min-validation-avg-net", type=float, default=0.0)
    parser.add_argument("--min-recent-net", type=float, default=0.0)
    parser.add_argument("--max-day-contribution", type=float, default=0.35)
    parser.add_argument("--max-recent-day-contribution", type=float, default=0.50)
    args = parser.parse_args(argv)

    report = json.loads(args.summary.read_text(encoding="utf-8"))
    rows = report.get(args.source, [])[: args.limit]
    sessions = load_rth_sessions(args.data)
    last_session = date.fromisoformat(max(sessions))
    recent_start = last_session - timedelta(days=args.recent_days)

    audit_rows = []
    best_pass_trades: list[Trade] = []
    for rank, row in enumerate(rows, start=1):
        params = StrategyParams(**row["params"])
        trades = backtest_strategy(sessions, params)
        metrics_all = summarize_trades(trades)
        metrics_validation = summarize_trades(
            [trade for trade in trades if trade.session_date >= report["split_date"]]
        )
        recent_trades = [
            trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start
        ]
        metrics_recent = summarize_trades(recent_trades)
        daily = daily_pnl(trades)
        recent_daily = daily_pnl(recent_trades)
        concentration = positive_day_contribution(daily)
        recent_concentration = positive_day_contribution(recent_daily)
        outcome_counts = Counter(trade.outcome for trade in trades)
        failures = stability_failures(
            metrics_all,
            metrics_validation,
            metrics_recent,
            concentration,
            recent_concentration,
            args,
        )
        passes = not failures
        if passes and not best_pass_trades:
            best_pass_trades = trades
        audit_rows.append(
            {
                "rank": rank,
                "passes": passes,
                "failures": ";".join(failures),
                "family": params.family,
                "side_mode": params.side_mode,
                "all_trades": metrics_all["trades"],
                "all_win_rate": metrics_all["win_rate"],
                "all_avg_net_pnl": metrics_all["avg_net_pnl"],
                "all_total_net_pnl": metrics_all["total_net_pnl"],
                "all_profit_factor": metrics_all["profit_factor"],
                "all_max_drawdown": metrics_all["max_drawdown"],
                "validation_trades": metrics_validation["trades"],
                "validation_win_rate": metrics_validation["win_rate"],
                "validation_avg_net_pnl": metrics_validation["avg_net_pnl"],
                "validation_total_net_pnl": metrics_validation["total_net_pnl"],
                "recent_trades": metrics_recent["trades"],
                "recent_win_rate": metrics_recent["win_rate"],
                "recent_avg_net_pnl": metrics_recent["avg_net_pnl"],
                "recent_total_net_pnl": metrics_recent["total_net_pnl"],
                "positive_days": sum(1 for value in daily.values() if value > 0),
                "negative_days": sum(1 for value in daily.values() if value < 0),
                "recent_positive_days": sum(1 for value in recent_daily.values() if value > 0),
                "recent_negative_days": sum(1 for value in recent_daily.values() if value < 0),
                "largest_positive_day": round(max([0.0, *daily.values()]), 2),
                "worst_day": round(min([0.0, *daily.values()]), 2),
                "max_day_contribution": round(concentration, 4),
                "recent_largest_positive_day": round(max([0.0, *recent_daily.values()]), 2),
                "recent_worst_day": round(min([0.0, *recent_daily.values()]), 2),
                "recent_max_day_contribution": round(recent_concentration, 4),
                "target_rate": metrics_all.get("target_rate", 0.0),
                "stop_rate": metrics_all.get("stop_rate", 0.0),
                "daily_loss_stop_count": outcome_counts.get("daily_loss_stop", 0),
                "strategy_key": params.key(),
            }
        )

    audit_rows.sort(
        key=lambda item: (
            item["passes"],
            item["validation_avg_net_pnl"],
            item["recent_total_net_pnl"],
            item["all_avg_net_pnl"],
        ),
        reverse=True,
    )
    write_audit_csv(args.out, audit_rows)
    best_trades_path = args.out.with_name("mnq_scalp_stability_best_trades.csv")
    if best_pass_trades:
        write_trades_csv(best_trades_path, best_pass_trades)

    print(
        json.dumps(
            {
                "summary": str(args.summary),
                "source": args.source,
                "audited": len(audit_rows),
                "passes": sum(1 for row in audit_rows if row["passes"]),
                "recent_start": recent_start.isoformat(),
                "output": str(args.out),
                "best_pass_trades": str(best_trades_path) if best_pass_trades else None,
                "top": audit_rows[:5],
            },
            indent=2,
        )
    )
    return 0


def daily_pnl(trades: list[Trade]) -> dict[str, float]:
    values: dict[str, float] = defaultdict(float)
    for trade in trades:
        values[trade.session_date] += trade.net_pnl
    return {key: round(value, 2) for key, value in sorted(values.items())}


def positive_day_contribution(daily: dict[str, float]) -> float:
    total = sum(daily.values())
    if total <= 0:
        return 1.0
    positive_values = [value for value in daily.values() if value > 0]
    if not positive_values:
        return 1.0
    return max(positive_values) / total


def stability_failures(
    metrics_all: dict[str, Any],
    metrics_validation: dict[str, Any],
    metrics_recent: dict[str, Any],
    concentration: float,
    recent_concentration: float,
    args: argparse.Namespace,
) -> list[str]:
    failures = []
    if metrics_all["trades"] < args.min_all_trades:
        failures.append("all_trades")
    if metrics_validation["trades"] < args.min_validation_trades:
        failures.append("validation_trades")
    if metrics_recent["trades"] < args.min_recent_trades:
        failures.append("recent_trades")
    if metrics_all["win_rate"] < args.min_win_rate:
        failures.append("all_win_rate")
    if metrics_validation["win_rate"] < args.min_validation_win_rate:
        failures.append("validation_win_rate")
    if metrics_all["avg_net_pnl"] < args.min_avg_net:
        failures.append("all_avg_net")
    if metrics_validation["avg_net_pnl"] < args.min_validation_avg_net:
        failures.append("validation_avg_net")
    if metrics_recent["total_net_pnl"] < args.min_recent_net:
        failures.append("recent_net")
    if concentration > args.max_day_contribution:
        failures.append("max_day_contribution")
    if recent_concentration > args.max_recent_day_contribution:
        failures.append("recent_day_contribution")
    return failures


def write_audit_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if rows:
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
