from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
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
from verify_tqqq_action_policy_goal_constraints import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_ORDERS,
    backtest_action_policy,
    build_summary,
    parse_float_csv,
)
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_hold_cut_sensitivity_20260629_v1"


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay q0.45 action-policy with shorter max-hold diagnostics.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--hold-minutes", default="45,30,20,15,10")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fallback-fill-through-cents", type=float, default=3.0)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-monthly-return-pct", type=float, default=0.01)
    parser.add_argument("--stress-adverse-cents", default="5,8")
    args = parser.parse_args()

    sessions = load_rth_sessions(args.data)
    dates = sorted(str(value) for value in sessions)
    split_date = validation_split_date(sessions)
    recent_start = pd.Timestamp(max(dates)).date() - pd.Timedelta(days=30)
    stress_values = [value / 100.0 for value in parse_float_csv(args.stress_adverse_cents)]

    base_orders = pd.read_csv(args.orders)
    base_orders["session_date"] = base_orders["session_date"].astype(str)
    base_orders["signal_index"] = pd.to_numeric(base_orders["signal_index"], errors="raise").astype(int)
    base_orders["limit_price"] = pd.to_numeric(base_orders["limit_price"], errors="raise")
    base_orders = base_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hold_values = [int(value) for value in parse_float_csv(args.hold_minutes)]
    summaries: list[dict[str, Any]] = []
    for hold in hold_values:
        variant_orders = base_orders.copy()
        variant_orders["wf_max_hold_minutes"] = variant_orders["wf_max_hold_minutes"].clip(upper=hold).astype(int)
        variant_args = argparse.Namespace(
            data=args.data,
            orders=args.orders,
            out_dir=args.out_dir,
            initial_capital=args.initial_capital,
            daily_loss_limit=args.daily_loss_limit,
            commission_per_share_side=args.commission_per_share_side,
            max_trades_per_day=args.max_trades_per_day,
            fallback_fill_through_cents=args.fallback_fill_through_cents,
            strategy_label=f"q0.450_hcut{hold}",
            target_win_rate=args.target_win_rate,
            target_monthly_return_pct=args.target_monthly_return_pct,
            stress_adverse_cents=args.stress_adverse_cents,
        )
        trades, audit = backtest_action_policy(variant_orders, sessions, variant_args)
        summary = build_summary(
            args=variant_args,
            dates=dates,
            split_date=split_date,
            recent_start=recent_start,
            selected_orders=variant_orders,
            trades=trades,
            execution_audit=audit,
            stress_values=stress_values,
        )
        summary["diagnostic_hold_cut_minutes"] = hold
        summary["diagnostic_note"] = "Validation-only hold-cut sensitivity; not a tuned/promoted strategy."
        summaries.append(summary)
        variant_dir = args.out_dir / f"hcut_{hold:02d}"
        variant_dir.mkdir(parents=True, exist_ok=True)
        write_rows(variant_dir / "trades.csv", [asdict(trade) for trade in trades])
        pd.DataFrame(summary["daily_rows"]).to_csv(variant_dir / "daily_pnl.csv", index=False)
        pd.DataFrame(summary["monthly_rows"]).to_csv(variant_dir / "monthly_pnl.csv", index=False)
        (variant_dir / "summary.json").write_text(
            json.dumps(to_native(summary), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    metrics = pd.DataFrame([metric_row(summary) for summary in summaries])
    monthly = pd.concat([monthly_rows(summary) for summary in summaries], ignore_index=True)
    metrics_path = args.out_dir / "q045_hold_cut_metrics.csv"
    monthly_path = args.out_dir / "q045_hold_cut_validation_monthly.csv"
    summary_path = args.out_dir / "q045_hold_cut_sensitivity_summary.json"
    report_path = args.out_dir / "q045_hold_cut_sensitivity_report.md"

    metrics.to_csv(metrics_path, index=False)
    monthly.to_csv(monthly_path, index=False)
    summary_path.write_text(json.dumps(to_native(summaries), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(
        render_report(metrics=metrics, monthly=monthly, outputs={
            "report": report_path,
            "metrics_csv": metrics_path,
            "monthly_csv": monthly_path,
            "summary_json": summary_path,
            "variant_dirs": args.out_dir,
        }),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "report": str(report_path),
                "metrics_csv": str(metrics_path),
                "monthly_csv": str(monthly_path),
                "summary_json": str(summary_path),
                "hold_values": hold_values,
            },
            indent=2,
        )
    )
    return 0


def metric_row(summary: dict[str, Any]) -> dict[str, Any]:
    validation = summary["validation"]
    recent = summary["recent"]
    gates = {row["gate"]: row["pass"] for row in summary["gate_rows"]}
    return {
        "hold_cut_minutes": summary["diagnostic_hold_cut_minutes"],
        "strategy_key": summary["strategy_key"],
        "validation_trades": validation["trades"],
        "validation_win_rate": validation["win_rate"],
        "validation_net_pnl": validation["total_net_pnl"],
        "validation_avg_monthly_net": summary["validation_avg_monthly_net_pnl"],
        "validation_avg_monthly_return_pct": summary["validation_avg_monthly_return_pct"],
        "validation_worst_day": summary["validation_worst_day"],
        "validation_max_drawdown": validation["max_drawdown"],
        "stress05_validation_net": summary["stress05c"]["validation"]["total_net_pnl"],
        "stress08_validation_net": summary["stress08c"]["validation"]["total_net_pnl"],
        "recent_trades": recent["trades"],
        "recent_win_rate": recent["win_rate"],
        "recent_net_pnl": recent["total_net_pnl"],
        "avg_hold_validation": validation["avg_hold_minutes"],
        "target_exits_validation": validation["target_exits"],
        "stop_exits_validation": validation["stop_exits"],
        "time_exits_validation": validation["time_exits"],
        "avg_monthly_primary_pass": summary["overall_goal_pass_average_monthly"],
        "strict_monthly_pass": gates.get("each_validation_calendar_month_ge_1pct", False),
    }


def monthly_rows(summary: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(summary["monthly_rows"])
    frame = frame[frame["period"] == "validation"].copy()
    frame.insert(0, "hold_cut_minutes", summary["diagnostic_hold_cut_minutes"])
    return frame[
        [
            "hold_cut_minutes",
            "month",
            "active_days",
            "trades",
            "net_pnl",
            "worst_day",
            "pass_1pct_month",
        ]
    ]


def render_report(*, metrics: pd.DataFrame, monthly: pd.DataFrame, outputs: dict[str, Path]) -> str:
    rows = []
    for row in metrics.sort_values("hold_cut_minutes", ascending=False).itertuples(index=False):
        rows.append(
            f"| h{row.hold_cut_minutes} | {row.validation_trades} | {pct(row.validation_win_rate)} | "
            f"{money(row.validation_net_pnl)} | {money(row.validation_avg_monthly_net)} | "
            f"{money(row.stress08_validation_net)} | {money(row.recent_net_pnl)} | "
            f"{money(row.validation_worst_day)} | {money(row.validation_max_drawdown)} | "
            f"{row.target_exits_validation}/{row.stop_exits_validation}/{row.time_exits_validation} | "
            f"{row.avg_monthly_primary_pass} | {row.strict_monthly_pass} |"
        )
    pivot = monthly.pivot(index="month", columns="hold_cut_minutes", values="net_pnl").reset_index()
    month_rows = []
    hold_cols = sorted([col for col in pivot.columns if isinstance(col, int)], reverse=True)
    for _, row in pivot.iterrows():
        values = [money(row[col]) for col in hold_cols]
        month_rows.append("| " + str(row["month"]) + " | " + " | ".join(values) + " |")

    best = metrics.sort_values(["avg_monthly_primary_pass", "validation_net_pnl"], ascending=[False, False]).iloc[0]
    h45 = metrics[metrics["hold_cut_minutes"] == 45].iloc[0]
    h30 = metrics[metrics["hold_cut_minutes"] == 30].iloc[0]
    h20 = metrics[metrics["hold_cut_minutes"] == 20].iloc[0]
    h30_net_retention = float(h30["validation_net_pnl"]) / float(h45["validation_net_pnl"])
    h20_net_retention = float(h20["validation_net_pnl"]) / float(h45["validation_net_pnl"])
    return "\n".join(
        [
            "# TQQQ q0.45 Hold-Cut Sensitivity",
            "",
            "Date: 2026-06-29",
            "",
            "## Scope",
            "",
            "This is a diagnostic replay of the same q0.45 action-policy selected orders. It changes only the max-hold cap and keeps TQQQ-only, limit entry, $20,000 initial capital, $0.03/share/side, $500 daily loss stop, main priority, and fill-through 3c.",
            "",
            "This is not a promoted tuned strategy. Any hold-cut choice would need fresh walk-forward/nested validation before being treated as a candidate.",
            "",
            "Calendar-month rows include the full split month, while trade-level validation metrics start at the strategy split date. Treat the split-month diagnostic cautiously.",
            "",
            "## Headline",
            "",
            f"The strongest validation-net row in this diagnostic is h{int(best['hold_cut_minutes'])}, with validation net {money(best['validation_net_pnl'])}.",
            "",
            f"h30 keeps {h30_net_retention:.1%} of h45 validation net and reduces max drawdown from {money(h45['validation_max_drawdown'])} to {money(h30['validation_max_drawdown'])}, but its win rate drops to {pct(h30['validation_win_rate'])}.",
            "",
            f"h20 has the highest validation win rate in this diagnostic at {pct(h20['validation_win_rate'])} and the lowest max drawdown at {money(h20['validation_max_drawdown'])}, but keeps only {h20_net_retention:.1%} of h45 validation net.",
            "",
            "## Metrics",
            "",
            "| Hold | Valid Trades | Win | Valid Net | Avg Monthly | Stress 8c | Recent 30d | Worst Day | Max DD | T/S/Time | Avg-Month Pass | Strict-Month Pass |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
            *rows,
            "",
            "## Validation Monthly Net",
            "",
            "| Month | " + " | ".join(f"h{hold}" for hold in hold_cols) + " |",
            "|---|" + "|".join("---:" for _ in hold_cols) + "|",
            *month_rows,
            "",
            "## Interpretation",
            "",
            "- If shorter holds preserve most of h45's return, q0.45 may be less dependent on long exposure than expected.",
            "- If shorter holds materially reduce return or win rate, the long-hold behavior is part of the edge and should be reviewed rather than automatically removed.",
            "- h45 remains the highest-return version; h30 is the main risk-reduction diagnostic to inspect, not an automatically better candidate.",
            "- h20 is the cleaner risk row but gives up too much return to be treated as an obvious replacement without retraining.",
            "- Strict calendar-month pass remains diagnostic only; this replay does not repair no-leak validation for a new tuned exit.",
            "",
            "## Outputs",
            "",
            *[f"- {name}: `{path}`" for name, path in outputs.items()],
            "",
        ]
    )


def money(value: Any) -> str:
    value = float(value)
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def pct(value: Any) -> str:
    return f"{float(value) * 100:.1f}%"


if __name__ == "__main__":
    raise SystemExit(main())
