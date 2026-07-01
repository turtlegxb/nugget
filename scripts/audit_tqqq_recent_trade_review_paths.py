from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_snapback_h8_uvxypre60ret_geq40_q0915_goal_verify_20260629_v1"
    / "tqqq_snapback_h8_uvxypre60ret_geq40_q0915_recent_30d_trade_review.csv"
)
DEFAULT_CANDLES = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_snapback_h8_uvxypre60ret_geq40_q0915_goal_verify_20260629_v1"
    / "recent_30d_path_audit"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit recent trade-review paths against 1m OHLC candles.")
    parser.add_argument("trades", nargs="?", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("candles", nargs="?", type=Path, default=DEFAULT_CANDLES)
    parser.add_argument("out_dir", nargs="?", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--pre-entry-minutes", type=int, default=30)
    parser.add_argument("--post-exit-minutes", type=int, default=15)
    parser.add_argument("--tolerance", type=float, default=0.0101)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trades = pd.read_csv(args.trades, parse_dates=["entry_time", "exit_time"])
    candles = pd.read_csv(args.candles, parse_dates=["timestamp"])
    candles = candles.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    candle_by_ts = candles.set_index("timestamp", drop=False)

    rows = [
        audit_trade(row, candles, candle_by_ts, args)
        for row in trades.to_dict("records")
    ]
    row_frame = pd.DataFrame(rows)
    row_path = args.out_dir / "recent_30d_path_audit_rows.csv"
    summary = build_summary(trades, row_frame, args)
    summary_path = args.out_dir / "recent_30d_path_audit_summary.json"
    report_path = args.out_dir / "recent_30d_path_audit_report.md"
    row_frame.to_csv(row_path, index=False)
    summary["outputs"] = {
        "rows_csv": str(row_path),
        "summary_json": str(summary_path),
        "report": str(report_path),
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(render_report(summary, row_frame), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, ensure_ascii=False))
    return 0


def audit_trade(
    row: dict[str, Any],
    candles: pd.DataFrame,
    candle_by_ts: pd.DataFrame,
    args: argparse.Namespace,
) -> dict[str, Any]:
    entry_time = pd.Timestamp(row["entry_time"])
    exit_time = pd.Timestamp(row["exit_time"])
    entry = float(row["entry"])
    exit_price = float(row["exit"])
    stop = float(row["stop"]) if pd.notna(row.get("stop")) else float("nan")
    target = float(row["target"]) if pd.notna(row.get("target")) else float("nan")
    side = str(row["side"])
    outcome = str(row.get("outcome", ""))
    fill_through = float(args.fill_through_cents) / 100.0
    window_start = entry_time - pd.Timedelta(minutes=int(args.pre_entry_minutes))
    window_end = exit_time + pd.Timedelta(minutes=int(args.post_exit_minutes))
    window = candles[(candles["timestamp"] >= window_start) & (candles["timestamp"] <= window_end)]
    entry_bar = lookup_bar(candle_by_ts, entry_time)
    exit_bar = lookup_bar(candle_by_ts, exit_time)

    entry_fill_ok = False
    if entry_bar:
        if side == "long":
            entry_fill_ok = float(entry_bar["low"]) <= entry - fill_through + float(args.tolerance)
        else:
            entry_fill_ok = float(entry_bar["high"]) >= entry + fill_through - float(args.tolerance)

    target_hit = False
    stop_hit = False
    exit_consistent = False
    if exit_bar:
        high = float(exit_bar["high"])
        low = float(exit_bar["low"])
        close = float(exit_bar["close"])
        if side == "long":
            target_hit = pd.notna(target) and high >= target - float(args.tolerance)
            stop_hit = pd.notna(stop) and low <= stop + float(args.tolerance)
        else:
            target_hit = pd.notna(target) and low <= target + float(args.tolerance)
            stop_hit = pd.notna(stop) and high >= stop - float(args.tolerance)
        if outcome == "target":
            exit_consistent = target_hit and abs(exit_price - target) <= float(args.tolerance)
        elif outcome == "stop":
            exit_consistent = stop_hit and abs(exit_price - stop) <= float(args.tolerance)
        elif outcome == "time_exit":
            exit_consistent = abs(exit_price - close) <= float(args.tolerance)
        else:
            exit_consistent = True

    notes: list[str] = []
    if len(window) == 0:
        notes.append("missing_review_window")
    if not entry_bar:
        notes.append("missing_entry_bar")
    if not exit_bar:
        notes.append("missing_exit_bar")
    if entry_bar and not entry_fill_ok:
        notes.append("entry_fill_through_not_visible_on_entry_bar")
    if exit_bar and not exit_consistent:
        notes.append("exit_price_not_consistent_with_outcome")
    if exit_bar and target_hit and stop_hit:
        notes.append("exit_bar_hits_stop_and_target")
    if entry_time == exit_time:
        notes.append("same_bar_entry_exit")

    return {
        "review_id": row.get("review_id", ""),
        "session_date": row["session_date"],
        "entry_time": entry_time.isoformat(),
        "exit_time": exit_time.isoformat(),
        "entry_time_et": entry_time.tz_convert("America/New_York").isoformat(),
        "exit_time_et": exit_time.tz_convert("America/New_York").isoformat(),
        "outcome": outcome,
        "side": side,
        "entry": entry,
        "exit": exit_price,
        "stop": stop,
        "target": target,
        "net_pnl": float(row["net_pnl"]),
        "hold_minutes": int(row["hold_minutes"]),
        "window_bars": int(len(window)),
        "entry_bar_found": bool(entry_bar),
        "exit_bar_found": bool(exit_bar),
        "entry_fill_through_ok": bool(entry_fill_ok),
        "exit_price_consistent": bool(exit_consistent),
        "exit_bar_hits_stop": bool(stop_hit),
        "exit_bar_hits_target": bool(target_hit),
        "exit_bar_hits_stop_and_target": bool(stop_hit and target_hit),
        "same_bar_entry_exit": bool(entry_time == exit_time),
        "notes": ";".join(notes),
    }


def lookup_bar(candle_by_ts: pd.DataFrame, timestamp: pd.Timestamp) -> dict[str, Any] | None:
    try:
        row = candle_by_ts.loc[timestamp]
    except KeyError:
        return None
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row.to_dict()


def build_summary(trades: pd.DataFrame, rows: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    daily = (
        trades.groupby("session_date", as_index=False)
        .agg(trades=("review_id", "count"), net_pnl=("net_pnl", "sum"))
        .sort_values("session_date")
    )
    total_net = float(trades["net_pnl"].sum()) if len(trades) else 0.0
    positive_daily = daily[daily["net_pnl"] > 0].sort_values("net_pnl", ascending=False)
    top_positive = positive_daily.head(3).to_dict("records")
    top_positive_net = float(positive_daily["net_pnl"].head(2).sum()) if len(positive_daily) else 0.0
    total_positive_net = float(positive_daily["net_pnl"].sum()) if len(positive_daily) else 0.0
    issue_rows = rows[rows["notes"].astype(str) != ""].copy()
    return {
        "trades": int(len(trades)),
        "active_trade_days": int(daily[daily["trades"] > 0]["session_date"].nunique()),
        "win_rate": float((trades["net_pnl"] > 0).mean()) if len(trades) else 0.0,
        "total_net_pnl": round(total_net, 6),
        "best_trade": row_summary(trades.loc[trades["net_pnl"].idxmax()]) if len(trades) else {},
        "worst_trade": row_summary(trades.loc[trades["net_pnl"].idxmin()]) if len(trades) else {},
        "top_positive_days": top_positive,
        "top2_positive_day_net": round(top_positive_net, 6),
        "top2_positive_share_of_total_net": round(top_positive_net / total_net, 6) if total_net else 0.0,
        "top2_positive_share_of_positive_day_net": round(top_positive_net / total_positive_net, 6) if total_positive_net else 0.0,
        "missing_review_windows": int((rows["window_bars"] == 0).sum()),
        "missing_entry_bars": int((~rows["entry_bar_found"]).sum()),
        "missing_exit_bars": int((~rows["exit_bar_found"]).sum()),
        "entry_fill_through_not_visible": int((~rows["entry_fill_through_ok"]).sum()),
        "exit_price_inconsistent": int((~rows["exit_price_consistent"]).sum()),
        "same_bar_entry_exit": int(rows["same_bar_entry_exit"].sum()),
        "exit_bar_stop_target_ambiguities": int(rows["exit_bar_hits_stop_and_target"].sum()),
        "issue_trades": int(len(issue_rows)),
        "issue_review_ids": issue_rows["review_id"].astype(str).tolist(),
        "fill_through_cents": float(args.fill_through_cents),
    }


def row_summary(row: pd.Series) -> dict[str, Any]:
    return {
        "review_id": row.get("review_id", ""),
        "session_date": row.get("session_date", ""),
        "entry_time": pd.Timestamp(row.get("entry_time")).isoformat(),
        "outcome": row.get("outcome", ""),
        "net_pnl": round(float(row.get("net_pnl", 0.0)), 6),
    }


def render_report(summary: dict[str, Any], rows: pd.DataFrame) -> str:
    lines = [
        "# TQQQ Recent 30d Path Audit",
        "",
        "## Summary",
        "",
        f"- trades: `{summary['trades']}`",
        f"- active trade days: `{summary['active_trade_days']}`",
        f"- win rate: `{summary['win_rate']:.2%}`",
        f"- total net PnL: `${summary['total_net_pnl']:,.2f}`",
        f"- missing review windows: `{summary['missing_review_windows']}`",
        f"- missing entry/exit bars: `{summary['missing_entry_bars']}` / `{summary['missing_exit_bars']}`",
        f"- entry fill-through not visible on entry bar: `{summary['entry_fill_through_not_visible']}`",
        f"- exit price inconsistent with outcome: `{summary['exit_price_inconsistent']}`",
        f"- same-bar entry/exit trades: `{summary['same_bar_entry_exit']}`",
        f"- exit-bar stop/target ambiguities: `{summary['exit_bar_stop_target_ambiguities']}`",
        f"- trades with audit notes: `{summary['issue_trades']}`",
        "",
        "## Concentration",
        "",
        f"- top 2 positive day net: `${summary['top2_positive_day_net']:,.2f}`",
        f"- top 2 positive day share of total net: `{summary['top2_positive_share_of_total_net']:.2%}`",
        f"- top 2 positive day share of positive-day net: `{summary['top2_positive_share_of_positive_day_net']:.2%}`",
        "",
        "| session_date | trades | net_pnl |",
        "|---|---:|---:|",
    ]
    for row in summary["top_positive_days"]:
        lines.append(f"| {row['session_date']} | {int(row['trades'])} | `${float(row['net_pnl']):,.2f}` |")
    lines.extend(["", "## Issue Rows", ""])
    issues = rows[rows["notes"].astype(str) != ""]
    if issues.empty:
        lines.append("No path-audit issue rows.")
    else:
        lines.append("| review_id | session_date | outcome | net_pnl | notes |")
        lines.append("|---|---|---|---:|---|")
        for row in issues.to_dict("records"):
            lines.append(
                f"| {row['review_id']} | {row['session_date']} | {row['outcome']} | "
                f"`${float(row['net_pnl']):,.2f}` | {row['notes']} |"
            )
    lines.extend(["", "## Outputs", ""])
    for key, value in summary["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
