from __future__ import annotations

import argparse
import csv
import json
import math
import sys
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

from nugget.strategy_research import Trade, load_rth_sessions  # noqa: E402
from mine_limit_order_scalp import backtest_limit_orders, group_orders  # noqa: E402
from refine_limit_order_context import apply_filter_set, parse_filter_set  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_SIGNALS = (
    ROOT_DIR
    / "data/research/scalp_limit_order_snapback_context_min100_daily65/mnq_limit_order_context_signals.csv"
)
DEFAULT_CANDIDATES = (
    ROOT_DIR
    / "data/research/scalp_limit_order_snapback_context_min100_daily65/mnq_limit_order_context_candidates.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_limit_order_snapback_context_min100_daily65"
DEFAULT_SCENARIO = {
    "name": "full_conservative",
    "through_ticks": 1,
    "slippage_ticks_per_side": 1,
    "entry_delay_bars": 0,
    "no_same_bar_exit": True,
    "stop_gap_to_open": True,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit monthly stability for limit-order context scalp candidates."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-candidates", type=int, default=40)
    parser.add_argument("--scenario", default="full_conservative")
    parser.add_argument("--min-trades", type=int, default=80)
    args = parser.parse_args(argv)

    if args.scenario != "full_conservative":
        raise ValueError("Only full_conservative is currently supported.")

    sessions = load_rth_sessions(args.data)
    signals = pd.read_csv(args.signals)
    candidates = pd.read_csv(args.candidates)
    selected = select_candidates(candidates, args.max_candidates, args.min_trades)

    rows: list[dict[str, Any]] = []
    monthly_rows: list[dict[str, Any]] = []
    for candidate in selected:
        filtered = apply_filter_set(signals, parse_filter_set(str(candidate["filter_spec"])))
        trades = backtest_limit_orders(
            group_orders(filtered),
            sessions,
            candidate,
            DEFAULT_SCENARIO,
            max_daily_floating_loss=float(candidate.get("max_daily_floating_loss", 300.0)),
            realized_daily_loss_limit=float(candidate.get("realized_daily_loss_limit", 65.0)),
            max_trades_per_day=int(candidate.get("max_trades_per_day", 2)),
        )
        metrics, monthly = stability_metrics(candidate, trades)
        rows.append(metrics)
        monthly_rows.extend(monthly)

    rows.sort(key=stability_sort_key, reverse=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.out_dir / "mnq_limit_order_context_stability_audit.csv"
    monthly_path = args.out_dir / "mnq_limit_order_context_stability_monthly.csv"
    report_path = args.out_dir / "mnq_limit_order_context_stability_report.md"
    write_rows(audit_path, rows)
    write_rows(monthly_path, monthly_rows)
    write_report(report_path, rows, audit_path, monthly_path)

    summary = {
        "audited_candidates": len(rows),
        "scenario": args.scenario,
        "audit": str(audit_path),
        "monthly": str(monthly_path),
        "report": str(report_path),
        "top_candidates": rows[:10],
    }
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def select_candidates(frame: pd.DataFrame, max_candidates: int, min_trades: int) -> list[dict[str, Any]]:
    subset = frame[frame["full_conservative_all_trades"] >= min_trades].copy()
    subset = subset[
        (subset["positive_all_scenarios"] == True)  # noqa: E712
        | (subset["full_conservative_formal_pass"] == True)  # noqa: E712
        | (subset["full_conservative_all_avg_net_pnl"] > 0)
    ]
    subset = subset.sort_values(
        [
            "full_conservative_formal_pass",
            "positive_all_scenarios",
            "full_conservative_all_avg_net_pnl",
            "full_conservative_all_trades",
        ],
        ascending=False,
    )
    return [to_native(row) for row in subset.head(max_candidates).to_dict("records")]


def stability_metrics(candidate: dict[str, Any], trades: list[Trade]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not trades:
        base = base_candidate_fields(candidate)
        return {**base, "trades": 0}, []

    trade_rows = [
        {
            "session_date": trade.session_date,
            "month": trade.session_date[:7],
            "net_pnl": trade.net_pnl,
            "won": trade.net_pnl > 0,
        }
        for trade in trades
    ]
    frame = pd.DataFrame(trade_rows)
    monthly = (
        frame.groupby("month")
        .agg(
            trades=("net_pnl", "size"),
            wins=("won", "sum"),
            net_pnl=("net_pnl", "sum"),
            avg_net_pnl=("net_pnl", "mean"),
        )
        .reset_index()
        .sort_values("month")
    )
    monthly["win_rate"] = monthly["wins"] / monthly["trades"]

    positive_months = int((monthly["net_pnl"] > 0).sum())
    negative_months = int((monthly["net_pnl"] < 0).sum())
    active_months = int(len(monthly))
    total_net = float(frame["net_pnl"].sum())
    gross_positive_months = float(monthly.loc[monthly["net_pnl"] > 0, "net_pnl"].sum())
    largest_positive_month = float(monthly["net_pnl"].max())
    largest_positive_month_share = (
        largest_positive_month / gross_positive_months if gross_positive_months > 0 else 0.0
    )
    worst_month_net = float(monthly["net_pnl"].min())
    median_month_net = float(monthly["net_pnl"].median())
    monthly_score = (
        (positive_months / active_months if active_months else 0.0)
        + min(0.5, max(0.0, median_month_net / 100.0))
        + min(0.5, max(0.0, total_net / 1000.0))
        - min(1.0, max(0.0, abs(worst_month_net) / 300.0))
        - min(0.75, max(0.0, largest_positive_month_share - 0.25))
    )

    base = base_candidate_fields(candidate)
    metrics = {
        **base,
        "trades": int(len(frame)),
        "wins": int(frame["won"].sum()),
        "win_rate": round(float(frame["won"].mean()), 4),
        "total_net_pnl": round(total_net, 2),
        "avg_net_pnl": round(float(frame["net_pnl"].mean()), 4),
        "active_months": active_months,
        "positive_months": positive_months,
        "negative_months": negative_months,
        "positive_month_rate": round(positive_months / active_months if active_months else 0.0, 4),
        "worst_month_net_pnl": round(worst_month_net, 2),
        "best_month_net_pnl": round(largest_positive_month, 2),
        "median_month_net_pnl": round(median_month_net, 2),
        "largest_positive_month_share": round(largest_positive_month_share, 4),
        "monthly_stability_score": round(monthly_score, 4),
    }

    monthly_rows = []
    for row in monthly.to_dict("records"):
        monthly_rows.append(
            {
                "filter_key": candidate["filter_key"],
                "filter_spec": candidate["filter_spec"],
                "target_points": candidate["target_points"],
                "stop_points": candidate["stop_points"],
                "max_hold_minutes": candidate["max_hold_minutes"],
                "month": row["month"],
                "trades": int(row["trades"]),
                "wins": int(row["wins"]),
                "win_rate": round(float(row["win_rate"]), 4),
                "net_pnl": round(float(row["net_pnl"]), 2),
                "avg_net_pnl": round(float(row["avg_net_pnl"]), 4),
            }
        )
    return metrics, monthly_rows


def base_candidate_fields(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "filter_key": candidate["filter_key"],
        "filter_spec": candidate["filter_spec"],
        "target_points": candidate["target_points"],
        "stop_points": candidate["stop_points"],
        "max_hold_minutes": candidate["max_hold_minutes"],
        "signal_count": candidate.get("signal_count", ""),
        "candidate_positive_all_scenarios": candidate.get("positive_all_scenarios", ""),
        "candidate_full_conservative_formal_pass": candidate.get("full_conservative_formal_pass", ""),
        "candidate_full_conservative_all_trades": candidate.get("full_conservative_all_trades", ""),
        "candidate_full_conservative_all_win_rate": candidate.get("full_conservative_all_win_rate", ""),
        "candidate_full_conservative_all_avg_net_pnl": candidate.get("full_conservative_all_avg_net_pnl", ""),
        "candidate_full_conservative_validation_win_rate": candidate.get(
            "full_conservative_validation_win_rate", ""
        ),
        "candidate_full_conservative_validation_avg_net_pnl": candidate.get(
            "full_conservative_validation_avg_net_pnl", ""
        ),
        "candidate_full_conservative_recent_total_net_pnl": candidate.get(
            "full_conservative_recent_total_net_pnl", ""
        ),
        "candidate_min_all_scenario_avg_net_pnl": candidate.get("min_all_scenario_avg_net_pnl", ""),
    }


def stability_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("positive_month_rate", 0.0),
        row.get("monthly_stability_score", -999999.0),
        row.get("worst_month_net_pnl", -999999.0),
        row.get("trades", 0),
        row.get("avg_net_pnl", -999999.0),
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(to_native(row))


def write_report(path: Path, rows: list[dict[str, Any]], audit_path: Path, monthly_path: Path) -> None:
    top = rows[0] if rows else None
    target_rows = [
        row
        for row in rows
        if bool(row.get("candidate_positive_all_scenarios"))
        and float(row.get("candidate_full_conservative_all_win_rate", 0.0)) >= 0.60
    ]
    target_rows.sort(
        key=lambda row: (
            row.get("positive_month_rate", 0.0),
            row.get("monthly_stability_score", -999999.0),
            row.get("avg_net_pnl", -999999.0),
        ),
        reverse=True,
    )
    lines = [
        "# MNQ Limit-Order Context Stability Audit",
        "",
        "## Conclusion",
        "",
        conclusion(top),
        "",
        "This audit replays selected limit-order context candidates and scores monthly stability instead of only all-sample expectancy.",
        "",
        "## Top Candidate By Monthly Stability",
        "",
        format_candidate(top),
        "",
        "## Top 10",
        "",
    ]
    for index, row in enumerate(rows[:10], start=1):
        lines.append(
            f"- {index}. `{row['filter_spec']}` target={row['target_points']}/stop={row['stop_points']}/hold={row['max_hold_minutes']} "
            f"| trades={row['trades']} win={float(row['win_rate']):.2%} avg=${float(row['avg_net_pnl']):.2f} "
            f"| pos_months={row['positive_months']}/{row['active_months']} worst=${float(row['worst_month_net_pnl']):.2f} "
            f"| score={float(row['monthly_stability_score']):.2f}"
        )
    lines.extend(
        [
            "",
            "## 60% Win And Positive-Stress Subset",
            "",
        ]
    )
    if not target_rows:
        lines.append("- None")
    for index, row in enumerate(target_rows[:10], start=1):
        lines.append(
            f"- {index}. `{row['filter_spec']}` target={row['target_points']}/stop={row['stop_points']}/hold={row['max_hold_minutes']} "
            f"| trades={row['trades']} win={float(row['win_rate']):.2%} avg=${float(row['avg_net_pnl']):.2f} "
            f"| pos_months={row['positive_months']}/{row['active_months']} median=${float(row['median_month_net_pnl']):.2f} "
            f"| worst=${float(row['worst_month_net_pnl']):.2f} recent=${float(row['candidate_full_conservative_recent_total_net_pnl']):.2f}"
        )
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "A smoother monthly path is not proof of execution quality. Limit orders still need tick or bid/ask data because fill selection and queue priority dominate the manufacturing cost.",
            "",
            "## Artifacts",
            "",
            f"- Audit: `{audit_path}`",
            f"- Monthly rows: `{monthly_path}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion(top: dict[str, Any] | None) -> str:
    if not top:
        return "No candidates were audited."
    if float(top.get("positive_month_rate", 0.0)) >= 0.65 and float(top.get("avg_net_pnl", 0.0)) > 0:
        return "At least one limit-order scalp has a better monthly stability profile, but it still needs tick-level fill validation."
    return "The audited limit-order candidates remain too regime-dependent for promotion."


def format_candidate(row: dict[str, Any] | None) -> str:
    if not row:
        return "- None"
    return "\n".join(
        [
            f"- Filter: `{row['filter_key']}`",
            f"- Trades: {row['trades']} | win: {float(row['win_rate']):.2%} | avg: ${float(row['avg_net_pnl']):.2f} | total: ${float(row['total_net_pnl']):.2f}",
            f"- Months: {row['positive_months']}/{row['active_months']} positive | worst ${float(row['worst_month_net_pnl']):.2f} | median ${float(row['median_month_net_pnl']):.2f}",
            f"- Largest positive month share: {float(row['largest_positive_month_share']):.2%} | stability score {float(row['monthly_stability_score']):.2f}",
        ]
    )


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 10)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
