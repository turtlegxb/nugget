from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_Q045_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_goal_probe_20260629_v1"
DEFAULT_CANDLES = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_hold_risk_diagnostics_20260629_v1"


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose q0.45 action-policy hold-time risk.")
    parser.add_argument("--q045-dir", type=Path, default=DEFAULT_Q045_DIR)
    parser.add_argument("--candles", type=Path, default=DEFAULT_CANDLES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--long-hold-minutes", type=int, default=31)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = args.q045_dir / "tqqq_action_policy_goal_summary.json"
    trades_path = args.q045_dir / "tqqq_action_policy_goal_trades.csv"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    trades = load_trades(trades_path, summary)
    candles = load_candles(args.candles)

    validation = trades[trades["period"] == "validation"].copy()
    validation = add_path_stats(validation, candles)
    validation["hold_bucket"] = validation["hold_minutes"].apply(hold_bucket)
    validation["entry_time_bucket"] = validation["entry_minute_et"].apply(time_bucket)
    validation["long_hold"] = validation["hold_minutes"] >= args.long_hold_minutes
    validation["month"] = pd.to_datetime(validation["session_date"]).dt.to_period("M").astype(str)

    bucket_summary = summarize_group(validation, ["hold_bucket"])
    month_summary = summarize_group(validation, ["month", "long_hold"])
    time_summary = summarize_group(validation, ["entry_time_bucket", "long_hold"])
    outcome_summary = summarize_group(validation, ["outcome", "long_hold"])
    long_trades = validation[validation["long_hold"]].copy().sort_values(["session_date", "entry_time"])

    bucket_path = args.out_dir / "q045_validation_hold_bucket_summary.csv"
    month_path = args.out_dir / "q045_validation_hold_month_summary.csv"
    time_path = args.out_dir / "q045_validation_hold_time_bucket_summary.csv"
    outcome_path = args.out_dir / "q045_validation_hold_outcome_summary.csv"
    long_trades_path = args.out_dir / "q045_validation_long_hold_trades.csv"
    top_losses_path = args.out_dir / "q045_validation_long_hold_top_losses.csv"
    top_winners_path = args.out_dir / "q045_validation_long_hold_top_winners.csv"
    summary_json_path = args.out_dir / "q045_validation_hold_risk_summary.json"
    report_path = args.out_dir / "q045_validation_hold_risk_report.md"
    review_path = args.out_dir / "q045_validation_long_hold_trade_review.html"

    bucket_summary.to_csv(bucket_path, index=False)
    month_summary.to_csv(month_path, index=False)
    time_summary.to_csv(time_path, index=False)
    outcome_summary.to_csv(outcome_path, index=False)
    write_review_trades(long_trades, long_trades_path)
    long_trades.nsmallest(10, "net_pnl").to_csv(top_losses_path, index=False)
    long_trades.nlargest(10, "net_pnl").to_csv(top_winners_path, index=False)

    summary_payload = build_summary_payload(validation, long_trades, args.long_hold_minutes)
    summary_payload["outputs"] = {
        "report": str(report_path),
        "bucket_summary": str(bucket_path),
        "month_summary": str(month_path),
        "time_summary": str(time_path),
        "outcome_summary": str(outcome_path),
        "long_hold_trades": str(long_trades_path),
        "top_losses": str(top_losses_path),
        "top_winners": str(top_winners_path),
        "review_html": str(review_path),
        "summary_json": str(summary_json_path),
    }
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    report_path.write_text(
        render_report(
            summary=summary,
            payload=summary_payload,
            bucket_summary=bucket_summary,
            month_summary=month_summary,
            time_summary=time_summary,
            outcome_summary=outcome_summary,
            long_trades=long_trades,
            outputs=summary_payload["outputs"],
        ),
        encoding="utf-8",
    )

    print(json.dumps(summary_payload["outputs"], indent=2))
    return 0


def load_trades(path: Path, summary: dict[str, Any]) -> pd.DataFrame:
    trades = pd.read_csv(path, parse_dates=["entry_time", "exit_time"])
    split_date = pd.Timestamp(summary["split_date"]).date()
    trades["session_dt"] = pd.to_datetime(trades["session_date"]).dt.date
    trades["entry_et"] = trades["entry_time"].dt.tz_convert("America/New_York")
    trades["exit_et"] = trades["exit_time"].dt.tz_convert("America/New_York")
    trades["entry_minute_et"] = trades["entry_et"].dt.hour * 60 + trades["entry_et"].dt.minute
    trades["period"] = "pre_validation"
    trades.loc[trades["session_dt"] >= split_date, "period"] = "validation"
    return trades


def load_candles(path: Path) -> pd.DataFrame:
    candles = pd.read_csv(path, parse_dates=["timestamp"])
    candles = candles.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return candles


def add_path_stats(trades: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for trade in trades.itertuples(index=False):
        bars = candles[(candles["timestamp"] >= trade.entry_time) & (candles["timestamp"] <= trade.exit_time)]
        entry = float(trade.entry)
        if bars.empty:
            max_favorable = None
            max_adverse = None
            close_vs_entry = float(trade.exit) - entry
            path_bars = 0
        else:
            max_favorable = float(bars["high"].max()) - entry
            max_adverse = float(bars["low"].min()) - entry
            close_vs_entry = float(bars.iloc[-1]["close"]) - entry
            path_bars = int(len(bars))
        rows.append(
            {
                "max_favorable_per_share": max_favorable,
                "max_adverse_per_share": max_adverse,
                "exit_close_vs_entry": close_vs_entry,
                "path_bars": path_bars,
            }
        )
    stats = pd.DataFrame(rows, index=trades.index)
    return pd.concat([trades.reset_index(drop=True), stats.reset_index(drop=True)], axis=1)


def hold_bucket(minutes: float) -> str:
    if minutes == 0:
        return "00m"
    if minutes <= 5:
        return "01-05m"
    if minutes <= 15:
        return "06-15m"
    if minutes <= 30:
        return "16-30m"
    return "31-45m"


def time_bucket(entry_minute_et: int) -> str:
    buckets = [
        (570, 630, "09:30-10:30"),
        (630, 690, "10:30-11:30"),
        (690, 750, "11:30-12:30"),
        (750, 810, "12:30-13:30"),
        (810, 870, "13:30-14:30"),
        (870, 930, "14:30-15:30"),
        (930, 960, "15:30-16:00"),
    ]
    for start, end, label in buckets:
        if start <= entry_minute_et < end:
            return label
    return "outside-rth"


def summarize_group(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    def win_rate(values: pd.Series) -> float:
        return float((values > 0).mean()) if len(values) else 0.0

    grouped = (
        frame.groupby(group_cols, dropna=False)
        .agg(
            trades=("net_pnl", "size"),
            win_rate=("net_pnl", win_rate),
            net_pnl=("net_pnl", "sum"),
            avg_pnl=("net_pnl", "mean"),
            worst_trade=("net_pnl", "min"),
            best_trade=("net_pnl", "max"),
            avg_hold=("hold_minutes", "mean"),
            avg_mfe=("max_favorable_per_share", "mean"),
            avg_mae=("max_adverse_per_share", "mean"),
            target_exits=("outcome", lambda x: int((x == "target").sum())),
            stop_exits=("outcome", lambda x: int((x == "stop").sum())),
            time_exits=("outcome", lambda x: int((x == "time_exit").sum())),
        )
        .reset_index()
    )
    grouped["win_rate"] = grouped["win_rate"].round(4)
    for col in ["net_pnl", "avg_pnl", "worst_trade", "best_trade", "avg_hold", "avg_mfe", "avg_mae"]:
        grouped[col] = grouped[col].round(4)
    return grouped


def write_review_trades(trades: pd.DataFrame, path: Path) -> None:
    review_cols = [
        "strategy_key",
        "session_date",
        "motif",
        "side",
        "entry_index",
        "exit_index",
        "entry_time",
        "exit_time",
        "entry",
        "exit",
        "stop",
        "target",
        "gross_per_share",
        "commission_per_share",
        "net_per_share",
        "shares",
        "notional",
        "equity_before",
        "equity_after",
        "net_pnl",
        "outcome",
        "hold_minutes",
    ]
    out = trades[review_cols].copy()
    out.to_csv(path, index=False)


def build_summary_payload(validation: pd.DataFrame, long_trades: pd.DataFrame, long_hold_minutes: int) -> dict[str, Any]:
    short_trades = validation[~validation["long_hold"]].copy()
    return {
        "long_hold_threshold_minutes": long_hold_minutes,
        "validation_trades": int(len(validation)),
        "long_hold_trades": int(len(long_trades)),
        "long_hold_share_of_trades": round(len(long_trades) / len(validation), 4),
        "long_hold_net_pnl": round(float(long_trades["net_pnl"].sum()), 4),
        "long_hold_share_of_net": round(float(long_trades["net_pnl"].sum() / validation["net_pnl"].sum()), 4),
        "long_hold_win_rate": round(float((long_trades["net_pnl"] > 0).mean()), 4),
        "long_hold_worst_trade": round(float(long_trades["net_pnl"].min()), 4),
        "long_hold_best_trade": round(float(long_trades["net_pnl"].max()), 4),
        "long_hold_avg_hold": round(float(long_trades["hold_minutes"].mean()), 4),
        "shorter_hold_trades": int(len(short_trades)),
        "shorter_hold_net_pnl": round(float(short_trades["net_pnl"].sum()), 4),
        "shorter_hold_win_rate": round(float((short_trades["net_pnl"] > 0).mean()), 4),
        "shorter_hold_avg_hold": round(float(short_trades["hold_minutes"].mean()), 4),
        "validation_net_pnl": round(float(validation["net_pnl"].sum()), 4),
    }


def render_report(
    *,
    summary: dict[str, Any],
    payload: dict[str, Any],
    bucket_summary: pd.DataFrame,
    month_summary: pd.DataFrame,
    time_summary: pd.DataFrame,
    outcome_summary: pd.DataFrame,
    long_trades: pd.DataFrame,
    outputs: dict[str, str],
) -> str:
    long_months = month_summary[month_summary["long_hold"] == True].copy()  # noqa: E712
    long_times = time_summary[time_summary["long_hold"] == True].copy()  # noqa: E712
    long_outcomes = outcome_summary[outcome_summary["long_hold"] == True].copy()  # noqa: E712
    boundary_month = str(pd.Timestamp(summary["split_date"]).to_period("M"))
    failed_months = failed_month_contribution(
        month_summary,
        float(summary["target_monthly_net_pnl"]),
        boundary_month=boundary_month,
    )
    top_losses = long_trades.nsmallest(5, "net_pnl")
    top_winners = long_trades.nlargest(5, "net_pnl")
    return "\n".join(
        [
            "# TQQQ q0.45 Hold-Risk Diagnostics",
            "",
            "Date: 2026-06-29",
            "",
            "## Scope",
            "",
            f"Candidate: `{summary['strategy_key']}`.",
            "",
            "This diagnostic uses validation trades only and does not tune or filter the strategy. Long hold means hold_minutes >= 31.",
            "",
            "## Headline",
            "",
            f"- Validation trades: {payload['validation_trades']}.",
            f"- Long-hold trades: {payload['long_hold_trades']} ({payload['long_hold_share_of_trades']:.1%} of validation trades).",
            f"- Long-hold net PnL: {format_money(payload['long_hold_net_pnl'])} ({payload['long_hold_share_of_net']:.1%} of validation net).",
            f"- Long-hold win rate: {payload['long_hold_win_rate']:.1%}.",
            f"- Long-hold worst/best trade: {format_money(payload['long_hold_worst_trade'])} / {format_money(payload['long_hold_best_trade'])}.",
            "",
            "Interpretation: q0.45's long-hold sleeve is not merely a risk drag; it contributes a large positive share of validation net. The tradeoff is that the candidate relies on materially longer intraday exposure than q0.94, with 21 validation trades in the 31-45m bucket.",
            "",
            "## Hold Bucket Summary",
            "",
            to_markdown(bucket_summary),
            "",
            "## Long-Hold By Month",
            "",
            to_markdown(long_months),
            "",
            "## Long-Hold By Entry Time Bucket",
            "",
            to_markdown(long_times),
            "",
            "## Long-Hold By Outcome",
            "",
            to_markdown(long_outcomes),
            "",
            "## Failed-Month Contribution",
            "",
            "These rows show whether failed validation months are being hurt by long holds or by the shorter-hold part of the same q0.45 stream.",
            "",
            f"Boundary month `{boundary_month}` is excluded here because the trade-level validation window starts at `{summary['split_date']}`, while the calendar-month diagnostic reports the full month.",
            "",
            to_markdown(failed_months),
            "",
            "## Top Long-Hold Losses",
            "",
            to_markdown(trade_table(top_losses)),
            "",
            "## Top Long-Hold Winners",
            "",
            to_markdown(trade_table(top_winners)),
            "",
            "## Review Notes",
            "",
            "- The long-hold review page should be checked before promoting q0.45.",
            "- Focus on 45-minute time exits, because they are where the strategy carries the longest market exposure.",
            "- Also check whether late-day long holds require a cutoff or special handling before deployment replay.",
            "",
            "## Outputs",
            "",
            *[f"- {name}: `{path}`" for name, path in outputs.items()],
            "",
        ]
    )


def failed_month_contribution(
    month_summary: pd.DataFrame,
    target_monthly_net_pnl: float,
    *,
    boundary_month: str,
) -> pd.DataFrame:
    pivot = month_summary.pivot(index="month", columns="long_hold", values="net_pnl").fillna(0.0)
    pivot = pivot.rename(columns={False: "shorter_hold_net", True: "long_hold_net"})
    if "shorter_hold_net" not in pivot.columns:
        pivot["shorter_hold_net"] = 0.0
    if "long_hold_net" not in pivot.columns:
        pivot["long_hold_net"] = 0.0
    pivot["month_net"] = pivot["shorter_hold_net"] + pivot["long_hold_net"]
    failed = pivot[(pivot["month_net"] < target_monthly_net_pnl) & (pivot.index != boundary_month)].copy().reset_index()
    failed["target_net"] = target_monthly_net_pnl
    failed["gap_to_target"] = failed["month_net"] - target_monthly_net_pnl
    cols = ["month", "month_net", "long_hold_net", "shorter_hold_net", "target_net", "gap_to_target"]
    for col in cols[1:]:
        failed[col] = failed[col].round(4)
    return failed[cols]


def trade_table(frame: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "session_date",
        "entry_time",
        "exit_time",
        "entry_time_bucket",
        "hold_minutes",
        "outcome",
        "net_pnl",
        "max_favorable_per_share",
        "max_adverse_per_share",
    ]
    out = frame[cols].copy()
    out["entry_time"] = out["entry_time"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d %H:%M ET")
    out["exit_time"] = out["exit_time"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d %H:%M ET")
    return out


def to_markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = [str(col) for col in frame.columns]
    body_rows = []
    for _, row in frame.iterrows():
        body_rows.append([markdown_cell(row[col]) for col in frame.columns])
    rows = [columns] + body_rows
    widths = [max(len(str(row[index])) for row in rows) for index in range(len(columns))]
    header = "| " + " | ".join(str(value).ljust(widths[index]) for index, value in enumerate(columns)) + " |"
    separator = "| " + " | ".join("-" * widths[index] for index in range(len(columns))) + " |"
    lines = [header, separator]
    for row in body_rows:
        lines.append("| " + " | ".join(str(value).ljust(widths[index]) for index, value in enumerate(row)) + " |")
    return "\n".join(lines)


def markdown_cell(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def format_money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
