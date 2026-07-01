from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_Q094_DIR = ROOT_DIR / "data/research/tqqq_main_goal_capital_sim_20260629_v1"
DEFAULT_Q045_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_goal_probe_20260629_v1"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_goal_candidate_comparison_20260629_v1"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare TQQQ goal candidates under the same goal-verifier account rules.")
    parser.add_argument("--q094-dir", type=Path, default=DEFAULT_Q094_DIR)
    parser.add_argument("--q045-dir", type=Path, default=DEFAULT_Q045_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        load_candidate(
            label="q0.94 weak-time",
            candidate_dir=args.q094_dir,
            summary_name="tqqq_main_goal_summary.json",
            trades_name="tqqq_main_goal_trades.csv",
            monthly_name="tqqq_main_goal_monthly_pnl.csv",
        ),
        load_candidate(
            label="q0.45 action-policy",
            candidate_dir=args.q045_dir,
            summary_name="tqqq_action_policy_goal_summary.json",
            trades_name="tqqq_action_policy_goal_trades.csv",
            monthly_name="tqqq_action_policy_goal_monthly_pnl.csv",
        ),
    ]

    metrics = [candidate_metrics(candidate) for candidate in candidates]
    metrics_df = pd.DataFrame(metrics)
    metrics_path = args.out_dir / "tqqq_goal_candidate_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    monthly_df = build_monthly_compare(candidates)
    monthly_path = args.out_dir / "tqqq_goal_candidate_validation_month_compare.csv"
    monthly_df.to_csv(monthly_path, index=False)

    overlap_df = build_overlap_table(candidates, args.out_dir)
    overlap_path = args.out_dir / "tqqq_goal_candidate_trade_overlap.csv"
    overlap_df.to_csv(overlap_path, index=False)
    overlap_detail_path = args.out_dir / "tqqq_goal_candidate_interval_overlap_detail.csv"

    hold_df = build_hold_distribution(candidates)
    hold_path = args.out_dir / "tqqq_goal_candidate_hold_distribution.csv"
    hold_df.to_csv(hold_path, index=False)

    report_path = args.out_dir / "tqqq_goal_candidate_comparison_report.md"
    report_path.write_text(
        render_report(
            candidates=candidates,
            metrics_df=metrics_df,
            monthly_df=monthly_df,
            overlap_df=overlap_df,
            hold_df=hold_df,
            outputs={
                "metrics_csv": metrics_path,
                "monthly_csv": monthly_path,
                "overlap_csv": overlap_path,
                "overlap_detail_csv": overlap_detail_path,
                "hold_csv": hold_path,
                "report": report_path,
            },
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "report": str(report_path),
                "metrics_csv": str(metrics_path),
                "monthly_csv": str(monthly_path),
                "overlap_csv": str(overlap_path),
                "overlap_detail_csv": str(overlap_detail_path) if overlap_detail_path.exists() else "",
                "hold_csv": str(hold_path),
                "candidates": [candidate["label"] for candidate in candidates],
            },
            indent=2,
        )
    )
    return 0


def load_candidate(
    *,
    label: str,
    candidate_dir: Path,
    summary_name: str,
    trades_name: str,
    monthly_name: str,
) -> dict[str, Any]:
    summary_path = candidate_dir / summary_name
    trades_path = candidate_dir / trades_name
    monthly_path = candidate_dir / monthly_name
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    trades = pd.read_csv(trades_path, parse_dates=["entry_time", "exit_time"])
    monthly = pd.read_csv(monthly_path)
    split_date = pd.Timestamp(summary["split_date"]).date()
    recent_start = pd.Timestamp(summary["recent_start"]).date()
    trades["session_dt"] = pd.to_datetime(trades["session_date"]).dt.date
    trades["entry_et"] = trades["entry_time"].dt.tz_convert("America/New_York")
    trades["exit_et"] = trades["exit_time"].dt.tz_convert("America/New_York")
    trades["entry_minute_et"] = trades["entry_et"].dt.hour * 60 + trades["entry_et"].dt.minute
    trades["period"] = "pre_validation"
    trades.loc[trades["session_dt"] >= split_date, "period"] = "validation"
    trades["recent_flag"] = trades["session_dt"] >= recent_start
    return {
        "label": label,
        "dir": candidate_dir,
        "summary": summary,
        "summary_path": summary_path,
        "trades": trades,
        "trades_path": trades_path,
        "monthly": monthly,
        "monthly_path": monthly_path,
        "split_date": split_date,
        "recent_start": recent_start,
    }


def candidate_metrics(candidate: dict[str, Any]) -> dict[str, Any]:
    summary = candidate["summary"]
    validation = summary["validation"]
    recent = summary["recent"]
    execution = summary["execution_audit"]
    no_leak = summary["no_leak_audit"]
    gates = {row["gate"]: row["pass"] for row in summary["gate_rows"]}
    monthly_rows = pd.DataFrame(summary["monthly_rows"])
    validation_months = monthly_rows[monthly_rows["period"] == "validation"].copy()
    return {
        "candidate": candidate["label"],
        "strategy_key": summary["strategy_key"],
        "selected_orders": summary.get("selected_orders", summary.get("selected_orders_after_weak_time_veto")),
        "selected_sessions": summary.get("selected_sessions", summary.get("selected_sessions_after_weak_time_veto")),
        "attempted_after_priority": execution["attempted_after_priority"],
        "filled_trades_all": execution["filled_trades"],
        "missed_no_fill": execution["missed_no_fill"],
        "blocked_overlap_orders": execution.get("blocked_overlap_orders", 0),
        "daily_loss_stop_days": execution.get("daily_loss_stop_days", 0),
        "validation_trades": validation["trades"],
        "validation_win_rate": validation["win_rate"],
        "validation_net_pnl": validation["total_net_pnl"],
        "validation_avg_monthly_net": summary["validation_avg_monthly_net_pnl"],
        "validation_avg_monthly_return_pct": summary["validation_avg_monthly_return_pct"],
        "validation_max_drawdown": validation["max_drawdown"],
        "validation_worst_day": validation["worst_day"],
        "stress05_validation_net": summary["stress05c"]["validation"]["total_net_pnl"],
        "stress08_validation_net": summary["stress08c"]["validation"]["total_net_pnl"],
        "recent_trades": recent["trades"],
        "recent_win_rate": recent["win_rate"],
        "recent_net_pnl": recent["total_net_pnl"],
        "recent_max_drawdown": recent["max_drawdown"],
        "avg_hold_validation": validation["avg_hold_minutes"],
        "max_hold_validation": float(candidate["trades"].loc[candidate["trades"]["period"] == "validation", "hold_minutes"].max()),
        "target_exits_validation": validation["target_exits"],
        "stop_exits_validation": validation["stop_exits"],
        "time_exits_validation": validation["time_exits"],
        "avg_monthly_gate_pass": bool(summary["overall_goal_pass_average_monthly"]),
        "strict_monthly_gate_pass": bool(gates.get("each_validation_calendar_month_ge_1pct", False)),
        "validation_months_ge_200": int((validation_months["net_pnl"] >= summary["target_monthly_net_pnl"]).sum()),
        "validation_months_total": int(len(validation_months)),
        "failed_validation_months": "; ".join(
            f"{row.month}={format_money(row.net_pnl)}"
            for row in validation_months.itertuples(index=False)
            if float(row.net_pnl) < float(summary["target_monthly_net_pnl"])
        ),
        "no_lookahead_pass": bool(no_leak["overall_pass"]),
    }


def build_monthly_compare(candidates: list[dict[str, Any]]) -> pd.DataFrame:
    frames = []
    for candidate in candidates:
        monthly = candidate["monthly"].copy()
        monthly = monthly[monthly["period"] == "validation"].copy()
        monthly.insert(0, "candidate", candidate["label"])
        frames.append(monthly)
    long_df = pd.concat(frames, ignore_index=True)
    keep_cols = [
        "candidate",
        "month",
        "active_days",
        "trades",
        "net_pnl",
        "worst_day",
        "pass_1pct_month",
    ]
    return long_df[keep_cols].sort_values(["month", "candidate"]).reset_index(drop=True)


def build_overlap_table(candidates: list[dict[str, Any]], out_dir: Path) -> pd.DataFrame:
    left = candidates[0]["trades"].copy()
    right = candidates[1]["trades"].copy()
    split_date = max(candidates[0]["split_date"], candidates[1]["split_date"])
    recent_start = max(candidates[0]["recent_start"], candidates[1]["recent_start"])
    rows = []
    all_interval_overlaps = []
    for scope, start_date in [("validation", split_date), ("recent", recent_start)]:
        l_scope = left[left["session_dt"] >= start_date]
        r_scope = right[right["session_dt"] >= start_date]
        left_sessions = set(l_scope["session_date"])
        right_sessions = set(r_scope["session_date"])
        same_sessions = sorted(left_sessions & right_sessions)
        interval_overlaps = []
        for session in same_sessions:
            l_day = l_scope[l_scope["session_date"] == session]
            r_day = r_scope[r_scope["session_date"] == session]
            for l_trade in l_day.itertuples(index=False):
                for r_trade in r_day.itertuples(index=False):
                    if l_trade.entry_time <= r_trade.exit_time and r_trade.entry_time <= l_trade.exit_time:
                        interval_overlaps.append(
                            {
                                "scope": scope,
                                "session_date": session,
                                "left_entry": l_trade.entry_time.isoformat(),
                                "left_exit": l_trade.exit_time.isoformat(),
                                "left_pnl": l_trade.net_pnl,
                                "right_entry": r_trade.entry_time.isoformat(),
                                "right_exit": r_trade.exit_time.isoformat(),
                                "right_pnl": r_trade.net_pnl,
                            }
                        )
        all_interval_overlaps.extend(interval_overlaps)
        rows.append(
            {
                "scope": scope,
                "left_candidate": candidates[0]["label"],
                "right_candidate": candidates[1]["label"],
                "left_trades": len(l_scope),
                "right_trades": len(r_scope),
                "same_trade_days": len(same_sessions),
                "interval_overlap_pairs": len(interval_overlaps),
                "left_only_trade_days": len(left_sessions - right_sessions),
                "right_only_trade_days": len(right_sessions - left_sessions),
                "same_trade_day_list": "; ".join(same_sessions),
            }
        )
    detail_df = pd.DataFrame(all_interval_overlaps)
    if not detail_df.empty:
        detail_path = out_dir / "tqqq_goal_candidate_interval_overlap_detail.csv"
        detail_path.parent.mkdir(parents=True, exist_ok=True)
        detail_df.to_csv(detail_path, index=False)
    return pd.DataFrame(rows)


def build_hold_distribution(candidates: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    bins = [
        ("0m", lambda s: s == 0),
        ("1-5m", lambda s: (s >= 1) & (s <= 5)),
        ("6-15m", lambda s: (s >= 6) & (s <= 15)),
        ("16-30m", lambda s: (s >= 16) & (s <= 30)),
        ("31-45m", lambda s: (s >= 31) & (s <= 45)),
    ]
    for candidate in candidates:
        validation = candidate["trades"][candidate["trades"]["period"] == "validation"].copy()
        holds = validation["hold_minutes"].astype(float)
        row: dict[str, Any] = {
            "candidate": candidate["label"],
            "validation_trades": int(len(validation)),
            "avg_hold": float(holds.mean()) if len(holds) else 0.0,
            "median_hold": float(holds.median()) if len(holds) else 0.0,
            "p90_hold": float(holds.quantile(0.9)) if len(holds) else 0.0,
            "max_hold": float(holds.max()) if len(holds) else 0.0,
        }
        for label, mask_func in bins:
            row[f"hold_{label}_trades"] = int(mask_func(holds).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def render_report(
    *,
    candidates: list[dict[str, Any]],
    metrics_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    overlap_df: pd.DataFrame,
    hold_df: pd.DataFrame,
    outputs: dict[str, Path],
) -> str:
    metric_rows = []
    for row in metrics_df.itertuples(index=False):
        metric_rows.append(
            "| {candidate} | {trades} | {win} | {net} | {avg_month} | {stress8} | {recent} | {worst} | {dd} | {avg_pass} | {strict} |".format(
                candidate=row.candidate,
                trades=row.validation_trades,
                win=format_pct(row.validation_win_rate),
                net=format_money(row.validation_net_pnl),
                avg_month=format_money(row.validation_avg_monthly_net),
                stress8=format_money(row.stress08_validation_net),
                recent=format_money(row.recent_net_pnl),
                worst=format_money(row.validation_worst_day),
                dd=format_money(row.validation_max_drawdown),
                avg_pass=str(row.avg_monthly_gate_pass),
                strict=str(row.strict_monthly_gate_pass),
            )
        )

    monthly_pivot = monthly_df.pivot(index="month", columns="candidate", values="net_pnl").reset_index()
    monthly_rows = []
    labels = list(metrics_df["candidate"])
    for _, row in monthly_pivot.iterrows():
        left = row.get(labels[0])
        right = row.get(labels[1])
        monthly_rows.append(
            f"| {row['month']} | {format_money(left)} | {format_money(right)} | {format_money((right or 0) - (left or 0))} |"
        )

    overlap_rows = []
    for row in overlap_df.itertuples(index=False):
        overlap_rows.append(
            f"| {row.scope} | {row.left_trades} | {row.right_trades} | {row.same_trade_days} | {row.interval_overlap_pairs} | {row.left_only_trade_days} | {row.right_only_trade_days} |"
        )

    hold_rows = []
    for _, row in hold_df.iterrows():
        hold_rows.append(
            f"| {row['candidate']} | {row['avg_hold']:.1f} | {row['median_hold']:.1f} | {row['p90_hold']:.1f} | {row['max_hold']:.0f} | {row['hold_0m_trades']} | {row['hold_1-5m_trades']} | {row['hold_6-15m_trades']} | {row['hold_16-30m_trades']} | {row['hold_31-45m_trades']} |"
        )

    q094 = metrics_df[metrics_df["candidate"] == "q0.94 weak-time"].iloc[0]
    q045 = metrics_df[metrics_df["candidate"] == "q0.45 action-policy"].iloc[0]
    if q045["avg_monthly_gate_pass"] and not q045["strict_monthly_gate_pass"]:
        recommendation = (
            "Under the current average-monthly goal interpretation, q0.45 action-policy is the stronger replacement challenger. "
            "It more than doubles validation net PnL and stress 8c net, but it should not be promoted until the recent K-line review and hold-time risk check are accepted."
        )
    else:
        recommendation = "No candidate should be promoted without additional work."

    return "\n".join(
        [
            "# TQQQ Goal Candidate Comparison",
            "",
            "Date: 2026-06-29",
            "",
            "## Scope",
            "",
            "This comparison uses the existing goal-verifier outputs only. Both candidates are evaluated with TQQQ-only, limit entry, $20,000 initial capital, $0.03/share/side, $500 daily loss stop, main priority, and fill-through 3c.",
            "",
            "It compares replacement candidates. It does not blend the two streams or tune parameters on validation.",
            "",
            "## Headline",
            "",
            recommendation,
            "",
            "## Metrics",
            "",
            "| Candidate | Valid Trades | Win | Valid Net | Avg Monthly | Stress 8c | Recent 30d | Worst Day | Max DD | Avg-Month Pass | Strict-Month Pass |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
            *metric_rows,
            "",
            "## Validation Monthly Net",
            "",
            "| Month | q0.94 weak-time | q0.45 action-policy | q0.45 minus q0.94 |",
            "|---|---:|---:|---:|",
            *monthly_rows,
            "",
            "## Trade-Day And Interval Overlap",
            "",
            "| Scope | q0.94 Trades | q0.45 Trades | Same Trade Days | Interval Overlap Pairs | q0.94 Only Days | q0.45 Only Days |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *overlap_rows,
            "",
            "## Validation Hold Distribution",
            "",
            "| Candidate | Avg | Median | P90 | Max | 0m | 1-5m | 6-15m | 16-30m | 31-45m |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *hold_rows,
            "",
            "## Interpretation",
            "",
            f"- q0.45 validation net is {format_money(q045.validation_net_pnl)}, versus q0.94 {format_money(q094.validation_net_pnl)}.",
            f"- q0.45 stress 8c validation net is {format_money(q045.stress08_validation_net)}, versus q0.94 {format_money(q094.stress08_validation_net)}.",
            f"- q0.45 validation win rate is {format_pct(q045.validation_win_rate)}, closer to the 60% floor than q0.94 {format_pct(q094.validation_win_rate)}.",
            f"- q0.45 validation max drawdown is {format_money(q045.validation_max_drawdown)}, worse than q0.94 {format_money(q094.validation_max_drawdown)}.",
            "- Both candidates fail strict calendar-month diagnostics, so neither supports a claim of every validation month >= 1%.",
            "- q0.45 has materially longer hold exposure. The review path should focus on whether the 31-45 minute trades are acceptable and whether same-minute target fills are realistic enough under the current fill-through assumption.",
            "",
            "## Outputs",
            "",
            *[f"- {name}: `{path}`" for name, path in outputs.items()],
            "",
        ]
    )


def format_money(value: Any) -> str:
    if pd.isna(value):
        return ""
    value = float(value)
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def format_pct(value: Any) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value) * 100:.1f}%"


if __name__ == "__main__":
    raise SystemExit(main())
