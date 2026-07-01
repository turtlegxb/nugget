from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REVIEW = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_shortgate_top01_action_score_q050_goal_probe_20260629_v1"
    / "tqqq_shortgate_action_score_q050_recent_30d_trade_review.csv"
)
DEFAULT_HTML = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_shortgate_top01_action_score_q050_goal_probe_20260629_v1"
    / "tqqq_shortgate_action_score_q050_recent_30d_trade_review.html"
)
DEFAULT_CANDLES = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_shortgate_q050_recent_review_audit_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a TQQQ trade review CSV/HTML against 1m candles.")
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--candles", type=Path, default=DEFAULT_CANDLES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--label", default="q050_recent")
    parser.add_argument("--title", default="TQQQ q0.50 Recent 30d K-Line Review Audit")
    parser.add_argument("--pre-entry-minutes", type=int, default=30)
    parser.add_argument("--post-exit-minutes", type=int, default=15)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    candles = load_candles(args.candles)
    review = load_review(args.review)
    html_text = args.html.read_text(encoding="utf-8") if args.html.exists() else ""

    rows = []
    focus_rows = []
    for trade in review.to_dict("records"):
        row = audit_trade(trade, candles, args)
        rows.append(row)
        if row["needs_attention"]:
            focus_rows.append(row)

    audit = pd.DataFrame(rows)
    focus = pd.DataFrame(focus_rows)
    decisions = review_decision_rows(audit)
    audit_csv = args.out_dir / f"{args.label}_trade_path_audit.csv"
    focus_csv = args.out_dir / f"{args.label}_trade_path_attention.csv"
    decisions_csv = args.out_dir / f"{args.label}_trade_review_decisions.csv"
    summary_json = args.out_dir / f"{args.label}_trade_path_audit_summary.json"
    report_path = args.out_dir / f"{args.label}_trade_path_audit_report.md"
    audit.to_csv(audit_csv, index=False)
    focus.to_csv(focus_csv, index=False)
    decisions.to_csv(decisions_csv, index=False)

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "inputs": {
            "review": str(args.review),
            "html": str(args.html),
            "candles": str(args.candles),
        },
        "review_trades": int(len(review)),
        "label": args.label,
        "title": args.title,
        "outcome_counts": review["outcome"].value_counts().to_dict(),
        "net_pnl": float(review["net_pnl"].sum()) if len(review) else 0.0,
        "html_checks": {
            "html_exists": bool(args.html.exists()),
            "html_has_no_candle_data_text": bool("No candle data" in html_text),
            "html_case_sections": int(html_text.count('<section class="case"')),
            "html_svg_count": int(html_text.count("<svg")),
        },
        "path_checks": {
            "all_entry_bars_found": bool(audit["entry_bar_found"].all()) if len(audit) else False,
            "all_exit_bars_found": bool(audit["exit_bar_found"].all()) if len(audit) else False,
            "all_entry_prices_inside_bar": bool(audit["entry_price_inside_bar"].all()) if len(audit) else False,
            "all_exit_prices_inside_bar": bool(audit["exit_price_inside_bar"].all()) if len(audit) else False,
            "outcome_consistent_count": int(audit["outcome_consistent"].sum()) if len(audit) else 0,
            "attention_count": int(audit["needs_attention"].sum()) if len(audit) else 0,
            "intrabar_ambiguous_count": int(audit["intrabar_ambiguous"].sum()) if len(audit) else 0,
            "same_bar_exit_count": int(audit["same_bar_exit"].sum()) if len(audit) else 0,
            "target_trades": int((audit["outcome"] == "target").sum()) if len(audit) else 0,
            "stop_trades": int((audit["outcome"] == "stop").sum()) if len(audit) else 0,
            "time_exit_trades": int((audit["outcome"] == "time_exit").sum()) if len(audit) else 0,
        },
        "review_decisions": decisions["review_status"].value_counts().to_dict() if len(decisions) else {},
        "attention_ids": audit.loc[audit["needs_attention"], "review_id"].tolist() if len(audit) else [],
        "outputs": {
            "audit_csv": str(audit_csv),
            "focus_csv": str(focus_csv),
            "decisions_csv": str(decisions_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(write_report(summary, audit, focus, decisions), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_candles(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    frame["timestamp"] = frame["timestamp"].dt.tz_convert("UTC")
    return frame


def load_review(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for column in ["entry_time", "exit_time"]:
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="raise")
    for column in ["entry", "exit", "stop", "target", "gross_per_share", "net_per_share", "shares", "net_pnl"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["outcome"] = frame["outcome"].astype(str)
    return frame.sort_values(["entry_time", "exit_time"]).reset_index(drop=True)


def audit_trade(trade: dict[str, Any], candles: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    entry_time = pd.Timestamp(trade["entry_time"])
    exit_time = pd.Timestamp(trade["exit_time"])
    entry = float(trade["entry"])
    exit_price = float(trade["exit"])
    stop = float(trade["stop"])
    target = float(trade["target"])
    outcome = str(trade["outcome"])
    window_start = entry_time - pd.Timedelta(minutes=int(args.pre_entry_minutes))
    window_end = exit_time + pd.Timedelta(minutes=int(args.post_exit_minutes))
    window = candles[(candles["timestamp"] >= window_start) & (candles["timestamp"] <= window_end)].copy()
    trade_bars = candles[(candles["timestamp"] >= entry_time) & (candles["timestamp"] <= exit_time)].copy()

    entry_bar = exact_bar(candles, entry_time)
    exit_bar = exact_bar(candles, exit_time)
    entry_inside = inside_bar(entry_bar, entry)
    exit_inside = inside_bar(exit_bar, exit_price)

    target_hits = trade_bars[trade_bars["high"] >= target]
    stop_hits = trade_bars[trade_bars["low"] <= stop]
    first_target = ts_or_empty(target_hits)
    first_stop = ts_or_empty(stop_hits)
    same_bar_exit = bool(entry_time == exit_time)
    both_hit_same_first_bar = bool(first_target and first_stop and first_target == first_stop)
    exit_hit_ts = first_target if outcome == "target" else first_stop if outcome == "stop" else ""

    if outcome == "target":
        no_prior_stop = not first_stop or pd.Timestamp(first_stop) >= exit_time
        hit_matches_exit = bool(first_target and pd.Timestamp(first_target) == exit_time)
        outcome_consistent = bool(hit_matches_exit and no_prior_stop)
    elif outcome == "stop":
        no_prior_target = not first_target or pd.Timestamp(first_target) >= exit_time
        hit_matches_exit = bool(first_stop and pd.Timestamp(first_stop) == exit_time)
        outcome_consistent = bool(hit_matches_exit and no_prior_target)
    elif outcome == "time_exit":
        no_prior_target = not first_target or pd.Timestamp(first_target) >= exit_time
        no_prior_stop = not first_stop or pd.Timestamp(first_stop) >= exit_time
        hit_matches_exit = True
        outcome_consistent = bool(no_prior_target and no_prior_stop)
    else:
        hit_matches_exit = False
        outcome_consistent = False

    barrier_on_exit_bar = bool(
        (first_target and pd.Timestamp(first_target) == exit_time)
        or (first_stop and pd.Timestamp(first_stop) == exit_time)
    )
    intrabar_ambiguous = bool(both_hit_same_first_bar or same_bar_exit or (outcome == "time_exit" and barrier_on_exit_bar))
    missing_expected_window_bars = expected_minutes(window_start, window_end) - len(window)
    needs_attention = bool(
        not entry_inside
        or not exit_inside
        or not outcome_consistent
        or intrabar_ambiguous
        or missing_expected_window_bars > 0
    )
    attention_reason = []
    if not entry_inside:
        attention_reason.append("entry_price_outside_bar")
    if not exit_inside:
        attention_reason.append("exit_price_outside_bar")
    if not outcome_consistent:
        attention_reason.append("outcome_path_not_confirmed")
    if same_bar_exit:
        attention_reason.append("same_bar_exit")
    if both_hit_same_first_bar:
        attention_reason.append("target_and_stop_same_first_bar")
    if outcome == "time_exit" and barrier_on_exit_bar:
        attention_reason.append("time_exit_bar_touches_barrier")
    if missing_expected_window_bars > 0:
        attention_reason.append("missing_window_bars")

    return {
        "review_id": trade["review_id"],
        "session_date": trade["session_date"],
        "outcome": outcome,
        "entry_time": entry_time.isoformat(),
        "exit_time": exit_time.isoformat(),
        "hold_minutes": int(trade["hold_minutes"]),
        "entry": entry,
        "exit": exit_price,
        "stop": stop,
        "target": target,
        "net_pnl": float(trade["net_pnl"]),
        "entry_bar_found": bool(entry_bar is not None),
        "exit_bar_found": bool(exit_bar is not None),
        "entry_price_inside_bar": bool(entry_inside),
        "exit_price_inside_bar": bool(exit_inside),
        "first_target_time": first_target,
        "first_stop_time": first_stop,
        "exit_hit_time": str(exit_hit_ts),
        "hit_matches_exit": bool(hit_matches_exit),
        "outcome_consistent": bool(outcome_consistent),
        "same_bar_exit": same_bar_exit,
        "intrabar_ambiguous": intrabar_ambiguous,
        "window_bars": int(len(window)),
        "trade_bars": int(len(trade_bars)),
        "missing_expected_window_bars": int(missing_expected_window_bars),
        "entry_bar_open": value_or_none(entry_bar, "open"),
        "entry_bar_high": value_or_none(entry_bar, "high"),
        "entry_bar_low": value_or_none(entry_bar, "low"),
        "entry_bar_close": value_or_none(entry_bar, "close"),
        "exit_bar_open": value_or_none(exit_bar, "open"),
        "exit_bar_high": value_or_none(exit_bar, "high"),
        "exit_bar_low": value_or_none(exit_bar, "low"),
        "exit_bar_close": value_or_none(exit_bar, "close"),
        "needs_attention": needs_attention,
        "attention_reason": ";".join(attention_reason),
    }


def exact_bar(candles: pd.DataFrame, timestamp: pd.Timestamp) -> pd.Series | None:
    matched = candles[candles["timestamp"] == timestamp]
    if matched.empty:
        return None
    return matched.iloc[0]


def inside_bar(row: pd.Series | None, price: float) -> bool:
    if row is None:
        return False
    return bool(float(row["low"]) <= price <= float(row["high"]))


def ts_or_empty(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    return pd.Timestamp(frame.iloc[0]["timestamp"]).isoformat()


def expected_minutes(start: pd.Timestamp, end: pd.Timestamp) -> int:
    return int((end - start).total_seconds() // 60) + 1


def value_or_none(row: pd.Series | None, column: str) -> float | None:
    return None if row is None else float(row[column])


def review_decision_rows(audit: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in audit.iterrows():
        if bool(row["needs_attention"]):
            status = "question"
            quality = "ambiguous_1m_ohlc"
            if str(row["outcome"]) == "time_exit" and "time_exit_bar_touches_barrier" in str(row["attention_reason"]):
                notes = (
                    "The time-exit candle also touches a target or stop barrier. OHLC cannot prove whether the barrier "
                    "or the time exit should happen first inside that minute. Use tick data or a conservative execution rule."
                )
            elif bool(row["same_bar_exit"]):
                notes = (
                    "Entry and exit are in the same 1m candle. OHLC confirms both prices were traded, "
                    "but cannot prove intrabar order. Use tick data, a conservative next-bar rule, or drop/reprice this trade."
                )
            else:
                notes = (
                    "The 1m OHLC path is numerically inconsistent or ambiguous for this recorded outcome. "
                    "Use tick data or a conservative execution rule."
                )
        else:
            status = "confirmed"
            quality = "path_consistent"
            notes = (
                "Entry and exit prices are inside their corresponding 1m bars, and the first target/stop hit "
                "matches the recorded outcome without a prior opposite barrier."
            )
        rows.append(
            {
                "review_id": row["review_id"],
                "session_date": row["session_date"],
                "outcome": row["outcome"],
                "net_pnl": float(row["net_pnl"]),
                "review_status": status,
                "review_quality": quality,
                "review_notes": notes,
                "attention_reason": row["attention_reason"],
            }
        )
    return pd.DataFrame(rows)


def write_report(
    summary: dict[str, Any], audit: pd.DataFrame, focus: pd.DataFrame, decisions: pd.DataFrame
) -> str:
    lines = [
        f"# {summary['title']}",
        "",
        "## Scope",
        "",
        "- Audits the existing recent 30d review CSV/HTML against the Polygon 1m candle file.",
        "- Does not change strategy, thresholds, fills, or exits.",
        "- Flags bars that are numerically consistent but impossible to order intrabar using 1m OHLC.",
        "",
        "## Summary",
        "",
        f"- review trades: {summary['review_trades']}",
        f"- outcome counts: {summary['outcome_counts']}",
        f"- net PnL: ${summary['net_pnl']:,.2f}",
        f"- HTML case sections / SVGs: {summary['html_checks']['html_case_sections']} / {summary['html_checks']['html_svg_count']}",
        f"- HTML contains `No candle data`: {summary['html_checks']['html_has_no_candle_data_text']}",
        f"- all entry prices inside entry bar: {summary['path_checks']['all_entry_prices_inside_bar']}",
        f"- all exit prices inside exit bar: {summary['path_checks']['all_exit_prices_inside_bar']}",
        f"- outcome-consistent rows: {summary['path_checks']['outcome_consistent_count']}/{summary['review_trades']}",
        f"- attention rows: {summary['path_checks']['attention_count']}",
        f"- intrabar ambiguous rows: {summary['path_checks']['intrabar_ambiguous_count']}",
        f"- review decisions: {summary['review_decisions']}",
        "",
    ]
    if not focus.empty:
        lines.extend(
            [
                "## Attention Rows",
                "",
                "| review id | date | outcome | hold | entry | exit | reason | first target | first stop |",
                "|---|---|---|---:|---:|---:|---|---|---|",
            ]
        )
        for _, row in focus.iterrows():
            lines.append(
                f"| {row['review_id']} | {row['session_date']} | {row['outcome']} | "
                f"{int(row['hold_minutes'])} | {float(row['entry']):.2f} | {float(row['exit']):.2f} | "
                f"{row['attention_reason']} | {row['first_target_time']} | {row['first_stop_time']} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Review Decisions",
            "",
            "| review id | status | quality | notes |",
            "|---|---|---|---|",
        ]
    )
    for _, row in decisions.iterrows():
        lines.append(
            f"| {row['review_id']} | {row['review_status']} | {row['review_quality']} | "
            f"{row['review_notes']} |"
        )
    lines.append("")
    lines.extend(
        [
            "## All Recent Trades",
            "",
            "| review id | date | outcome | hold | net | outcome consistent | attention | reason |",
            "|---|---|---|---:|---:|---|---|---|",
        ]
    )
    for _, row in audit.iterrows():
        lines.append(
            f"| {row['review_id']} | {row['session_date']} | {row['outcome']} | {int(row['hold_minutes'])} | "
            f"${float(row['net_pnl']):,.2f} | {bool(row['outcome_consistent'])} | "
            f"{bool(row['needs_attention'])} | {row['attention_reason']} |"
        )
    lines.extend(["", "## Files", ""])
    for label, path in summary["outputs"].items():
        lines.append(f"- {label}: `{path}`")
    return "\n".join(lines) + "\n"


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


if __name__ == "__main__":
    raise SystemExit(main())
