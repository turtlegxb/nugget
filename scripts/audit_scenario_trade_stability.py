from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import median
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/scalp_liquidity_sweep_refine_or120_stop32_daily65_max2_depth1/"
    / "mnq_liquidity_sweep_refine_top_trades.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_trade_stability"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit monthly stability for a scenario trade CSV.")
    parser.add_argument("trades", nargs="?", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--scenario", default="full_conservative")
    parser.add_argument("--overlay", help="Optional overlay name filter for intratrade replay CSVs.")
    parser.add_argument(
        "--where",
        action="append",
        default=[],
        metavar="COLUMN=VALUE",
        help="Additional exact-match row filter. Can be repeated.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--label", help="Output filename prefix. Defaults to the trade CSV stem plus scenario.")
    args = parser.parse_args(argv)

    filters = parse_filters(args.where, overlay=args.overlay)
    trades = read_trades(args.trades, scenario=args.scenario, filters=filters)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    label = args.label or default_label(args.trades.stem, args.scenario, filters)
    monthly_rows, metrics = stability_summary(trades)

    monthly_path = args.out_dir / f"{label}_monthly.csv"
    report_path = args.out_dir / f"{label}_stability_report.md"
    write_rows(monthly_path, monthly_rows)
    write_report(report_path, args.trades, args.scenario, filters, metrics, monthly_path)

    summary = {
        "trades": str(args.trades),
        "scenario": args.scenario,
        "filters": filters,
        "monthly": str(monthly_path),
        "report": str(report_path),
        "metrics": metrics,
    }
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def parse_filters(filters: list[str], *, overlay: str | None = None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if overlay:
        parsed["overlay"] = overlay
    for item in filters:
        if "=" not in item:
            raise ValueError(f"Filter must use COLUMN=VALUE format: {item}")
        column, value = item.split("=", 1)
        column = column.strip()
        value = value.strip()
        if not column:
            raise ValueError(f"Filter column cannot be blank: {item}")
        if column in parsed and parsed[column] != value:
            raise ValueError(f"Conflicting filters for {column}: {parsed[column]} vs {value}")
        parsed[column] = value
    return parsed


def default_label(stem: str, scenario: str, filters: dict[str, str]) -> str:
    parts = [stem, scenario]
    parts.extend(f"{safe_label_piece(column)}_{safe_label_piece(value)}" for column, value in sorted(filters.items()))
    return "_".join(part for part in parts if part)


def safe_label_piece(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)


def read_trades(path: Path, *, scenario: str, filters: dict[str, str] | None = None) -> list[dict[str, Any]]:
    filters = filters or {}
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("scenario") != scenario:
                continue
            if any(row.get(column) != value for column, value in filters.items()):
                continue
            rows.append(
                {
                    "session_date": row["session_date"],
                    "net_pnl": float(row["net_pnl"]),
                    "won": float(row["net_pnl"]) > 0.0,
                    "outcome": row.get("outcome", ""),
                }
            )
    rows.sort(key=lambda row: row["session_date"])
    return rows


def stability_summary(trades: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not trades:
        return [], empty_metrics()

    monthly_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    daily_pnl: dict[str, float] = defaultdict(float)
    outcomes: dict[str, int] = defaultdict(int)
    for trade in trades:
        month = str(trade["session_date"])[:7]
        monthly_bucket[month].append(trade)
        daily_pnl[str(trade["session_date"])] += float(trade["net_pnl"])
        outcomes[str(trade.get("outcome", ""))] += 1

    monthly_rows: list[dict[str, Any]] = []
    cumulative = 0.0
    for month in sorted(monthly_bucket):
        month_trades = monthly_bucket[month]
        net = round(sum(float(row["net_pnl"]) for row in month_trades), 2)
        wins = sum(1 for row in month_trades if bool(row["won"]))
        cumulative = round(cumulative + net, 2)
        monthly_rows.append(
            {
                "month": month,
                "trades": len(month_trades),
                "wins": wins,
                "win_rate": round(wins / len(month_trades), 4),
                "net_pnl": net,
                "avg_net_pnl": round(net / len(month_trades), 4),
                "cumulative_net_pnl": cumulative,
            }
        )

    pnls = [float(row["net_pnl"]) for row in trades]
    wins = sum(1 for row in trades if bool(row["won"]))
    total_net = round(sum(pnls), 2)
    month_nets = [float(row["net_pnl"]) for row in monthly_rows]
    positive_months = sum(1 for value in month_nets if value > 0.0)
    negative_months = sum(1 for value in month_nets if value < 0.0)
    gross_positive_months = sum(value for value in month_nets if value > 0.0)
    best_month = max(month_nets)
    worst_month = min(month_nets)
    largest_positive_share = best_month / gross_positive_months if gross_positive_months > 0.0 else 0.0
    max_drawdown = cumulative_drawdown([float(row["net_pnl"]) for row in monthly_rows])
    recent_start = date.fromisoformat(str(trades[-1]["session_date"])) - timedelta(days=30)
    recent_trades = [row for row in trades if date.fromisoformat(str(row["session_date"])) >= recent_start]

    metrics = {
        "trades": len(trades),
        "wins": wins,
        "win_rate": round(wins / len(trades), 4),
        "total_net_pnl": total_net,
        "avg_net_pnl": round(total_net / len(trades), 4),
        "active_months": len(monthly_rows),
        "positive_months": positive_months,
        "negative_months": negative_months,
        "positive_month_rate": round(positive_months / len(monthly_rows), 4),
        "worst_month_net_pnl": round(worst_month, 2),
        "best_month_net_pnl": round(best_month, 2),
        "median_month_net_pnl": round(float(median(month_nets)), 2),
        "largest_positive_month_share": round(largest_positive_share, 4),
        "monthly_max_drawdown": round(max_drawdown, 2),
        "recent_30d_trades": len(recent_trades),
        "recent_30d_net_pnl": round(sum(float(row["net_pnl"]) for row in recent_trades), 2),
        "target_exits": outcomes.get("target", 0),
        "stop_exits": outcomes.get("stop", 0),
        "time_exits": outcomes.get("time_exit", 0),
        "time_cut_exits": outcomes.get("time_cut", 0),
        "managed_exits": sum(count for outcome, count in outcomes.items() if outcome.startswith("managed_")),
        "managed_stop_exits": outcomes.get("managed_stop", 0),
        "managed_ambiguous_stop_exits": outcomes.get("managed_ambiguous_stop", 0),
        "managed_stop_gap_open_exits": outcomes.get("managed_stop_gap_open", 0),
        "ambiguous_stop_exits": outcomes.get("ambiguous_stop", 0),
        "stop_gap_open_exits": outcomes.get("stop_gap_open", 0),
    }
    return monthly_rows, metrics


def empty_metrics() -> dict[str, Any]:
    return {
        "trades": 0,
        "wins": 0,
        "win_rate": 0.0,
        "total_net_pnl": 0.0,
        "avg_net_pnl": 0.0,
        "active_months": 0,
        "positive_months": 0,
        "negative_months": 0,
        "positive_month_rate": 0.0,
        "worst_month_net_pnl": 0.0,
        "best_month_net_pnl": 0.0,
        "median_month_net_pnl": 0.0,
        "largest_positive_month_share": 0.0,
        "monthly_max_drawdown": 0.0,
        "recent_30d_trades": 0,
        "recent_30d_net_pnl": 0.0,
        "target_exits": 0,
        "stop_exits": 0,
        "time_exits": 0,
        "time_cut_exits": 0,
        "managed_exits": 0,
        "managed_stop_exits": 0,
        "managed_ambiguous_stop_exits": 0,
        "managed_stop_gap_open_exits": 0,
        "ambiguous_stop_exits": 0,
        "stop_gap_open_exits": 0,
    }


def cumulative_drawdown(values: list[float]) -> float:
    cumulative = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        cumulative += value
        peak = max(peak, cumulative)
        worst = min(worst, cumulative - peak)
    return worst


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_report(
    path: Path,
    trades_path: Path,
    scenario: str,
    filters: dict[str, str],
    metrics: dict[str, Any],
    monthly_path: Path,
) -> None:
    filter_lines = [f"- Filter `{column}`: `{value}`" for column, value in sorted(filters.items())]
    lines = [
        "# MNQ Scenario Trade Stability Audit",
        "",
        "## Conclusion",
        "",
        conclusion(metrics),
        "",
        "## Summary",
        "",
        f"- Trades file: `{trades_path}`",
        f"- Scenario: `{scenario}`",
        *filter_lines,
        f"- Trades: {metrics['trades']} | win: {float(metrics['win_rate']):.2%} | avg: ${float(metrics['avg_net_pnl']):.2f} | total: ${float(metrics['total_net_pnl']):.2f}",
        f"- Months: {metrics['positive_months']}/{metrics['active_months']} positive | worst: ${float(metrics['worst_month_net_pnl']):.2f} | median: ${float(metrics['median_month_net_pnl']):.2f} | max DD: ${float(metrics['monthly_max_drawdown']):.2f}",
        f"- Recent 30d: {metrics['recent_30d_trades']} trades | ${float(metrics['recent_30d_net_pnl']):.2f}",
        f"- Exits: target={metrics['target_exits']}, stop={metrics['stop_exits']}, time={metrics['time_exits']}, time_cut={metrics['time_cut_exits']}, managed={metrics['managed_exits']}, ambiguous_stop={metrics['ambiguous_stop_exits']}, stop_gap_open={metrics['stop_gap_open_exits']}",
        "",
        "## Risk Interpretation",
        "",
        "Monthly stability is still only a bar-data audit. It cannot prove queue priority, bid/ask liquidity, or same-minute target/stop ordering.",
        "",
        "## Artifacts",
        "",
        f"- Monthly CSV: `{monthly_path}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion(metrics: dict[str, Any]) -> str:
    if metrics["trades"] == 0:
        return "No trades matched the requested scenario."
    if (
        float(metrics["win_rate"]) >= 0.60
        and float(metrics["avg_net_pnl"]) > 0.0
        and float(metrics["positive_month_rate"]) >= 0.55
    ):
        return "The scenario has a plausible monthly path, but execution quality still needs tick/bid-ask validation."
    if float(metrics["avg_net_pnl"]) > 0.0:
        return "The scenario is positive overall, but monthly stability or win-rate remains below promotion quality."
    return "The scenario does not have positive expectancy under this replay."


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
