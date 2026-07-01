from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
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
from mine_tqqq_scalps import Trade, round_cent, to_native, validation_split_date, write_rows  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_BASE_TRADES = (
    ROOT_DIR / "data/research/tqqq_time_exit_reduction/tqqq_relaxed_goal_timeexit_under20_trades.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_entry_execution"

ANCHORS = ("close", "close_minus_0.01", "close_minus_0.02", "vwap_or_close")
FILL_MODES = ("touch", "through_0.01", "open_only")
DEFAULT_TTLS = (1, 3, 5, 10)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stress the accepted TQQQ strategy with limit-entry execution rules."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--base-trades", type=Path, default=DEFAULT_BASE_TRADES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--target", type=float, default=1.00)
    parser.add_argument("--stop", type=float, default=0.30)
    parser.add_argument("--max-hold", type=int, default=70)
    parser.add_argument("--profit-age", type=int, default=40)
    parser.add_argument("--profit-min-gross", type=float, default=0.20)
    parser.add_argument("--ttls", default=",".join(str(value) for value in DEFAULT_TTLS))
    parser.add_argument("--export-rules", default="close|touch|ttl3,close|through_0.01|ttl3")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    base_trades = read_base_trades(args.base_trades)
    signals = build_limit_signals(base_trades, sessions)
    ttls = parse_int_csv(args.ttls)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[Trade]] = {}
    detail_by_key: dict[str, list[dict[str, Any]]] = {}

    baseline_metrics = summarize(base_trades, split_date, recent_start)
    baseline_row = {
        "entry_rule": "market_next_open",
        "anchor": "next_open",
        "fill_mode": "market",
        "ttl_bars": 0,
        "opportunities": len(signals),
        "fills": len(base_trades),
        "misses": 0,
        "fill_rate": 1.0,
        "missed_original_net_pnl": 0.0,
        "missed_original_winners": 0,
        "missed_original_losers": 0,
        **flatten_metrics(baseline_metrics),
    }
    rows.append(with_goal_checks(baseline_row))

    for anchor in ANCHORS:
        for fill_mode in FILL_MODES:
            for ttl in ttls:
                key = f"{anchor}|{fill_mode}|ttl{ttl}"
                trades, details = backtest_limit_variant(
                    signals,
                    sessions,
                    args,
                    anchor=anchor,
                    fill_mode=fill_mode,
                    ttl_bars=ttl,
                )
                metrics = summarize(trades, split_date, recent_start)
                miss_details = [item for item in details if not item["filled"]]
                row = {
                    "entry_rule": key,
                    "anchor": anchor,
                    "fill_mode": fill_mode,
                    "ttl_bars": ttl,
                    "opportunities": len(signals),
                    "fills": len(trades),
                    "misses": len(miss_details),
                    "fill_rate": len(trades) / len(signals) if signals else 0.0,
                    "missed_original_net_pnl": sum(float(item["original_net_pnl"]) for item in miss_details),
                    "missed_original_winners": sum(1 for item in miss_details if float(item["original_net_pnl"]) > 0),
                    "missed_original_losers": sum(1 for item in miss_details if float(item["original_net_pnl"]) <= 0),
                    **flatten_metrics(metrics),
                }
                rows.append(with_goal_checks(row))
                trades_by_key[key] = trades
                detail_by_key[key] = details

    rows.sort(key=sort_key, reverse=True)
    summary_path = args.out_dir / "limit_entry_summary.csv"
    write_rows(summary_path, rows)

    best_limit = next((row for row in rows if row["fill_mode"] != "market"), None)
    if best_limit:
        best_key = str(best_limit["entry_rule"])
        write_rows(args.out_dir / "limit_entry_best_trades.csv", [asdict(trade) for trade in trades_by_key[best_key]])
        write_rows(args.out_dir / "limit_entry_best_fill_details.csv", detail_by_key[best_key])

    for mode in FILL_MODES:
        mode_rows = [row for row in rows if row["fill_mode"] == mode]
        if not mode_rows:
            continue
        best_mode = max(mode_rows, key=sort_key)
        mode_key = str(best_mode["entry_rule"])
        file_stem = safe_file_stem(mode_key)
        write_rows(args.out_dir / f"limit_entry_best_{file_stem}_trades.csv", [asdict(trade) for trade in trades_by_key[mode_key]])
        write_rows(args.out_dir / f"limit_entry_best_{file_stem}_fill_details.csv", detail_by_key[mode_key])

    for rule in parse_rule_csv(args.export_rules):
        if rule not in trades_by_key:
            continue
        file_stem = safe_file_stem(rule)
        write_rows(args.out_dir / f"limit_entry_rule_{file_stem}_trades.csv", [asdict(trade) for trade in trades_by_key[rule]])
        write_rows(args.out_dir / f"limit_entry_rule_{file_stem}_fill_details.csv", detail_by_key[rule])

    report_path = args.out_dir / "limit_entry_report.md"
    write_report(report_path, args, rows, split_date, recent_start)
    summary = {
        "data": str(args.data),
        "base_trades": str(args.base_trades),
        "out_dir": str(args.out_dir),
        "signals": len(signals),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "tested_limit_variants": len(rows) - 1,
        "summary_csv": str(summary_path),
        "best_trades": str(args.out_dir / "limit_entry_best_trades.csv") if best_limit else "",
        "best_fill_details": str(args.out_dir / "limit_entry_best_fill_details.csv") if best_limit else "",
        "report": str(report_path),
        "top_rows": rows[:10],
    }
    (args.out_dir / "limit_entry_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def read_base_trades(path: Path) -> list[Trade]:
    frame = pd.read_csv(path)
    trades = []
    for row in frame.to_dict("records"):
        trades.append(
            Trade(
                strategy_key=str(row["strategy_key"]),
                session_date=str(row["session_date"]),
                motif=str(row["motif"]),
                side=str(row["side"]),
                entry_index=int(row["entry_index"]),
                exit_index=int(row["exit_index"]),
                entry_time=str(row["entry_time"]),
                exit_time=str(row["exit_time"]),
                entry=float(row["entry"]),
                exit=float(row["exit"]),
                stop=float(row["stop"]),
                target=float(row["target"]),
                gross_per_share=float(row["gross_per_share"]),
                commission_per_share=float(row["commission_per_share"]),
                net_per_share=float(row["net_per_share"]),
                shares=int(row["shares"]),
                notional=float(row["notional"]),
                equity_before=float(row["equity_before"]),
                equity_after=float(row["equity_after"]),
                net_pnl=float(row["net_pnl"]),
                outcome=str(row["outcome"]),
                hold_minutes=int(row["hold_minutes"]),
            )
        )
    return trades


def build_limit_signals(base_trades: list[Trade], sessions: dict[str, Any]) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    for trade in base_trades:
        session = sessions[trade.session_date]
        signal_index = trade.entry_index - 1
        if signal_index < 0:
            continue
        signals.append(
            {
                "session_date": trade.session_date,
                "signal_index": signal_index,
                "base_entry_index": trade.entry_index,
                "signal_time": session.timestamp[signal_index],
                "side": trade.side,
                "motif": trade.motif,
                "original_entry": trade.entry,
                "original_net_pnl": trade.net_pnl,
                "original_outcome": trade.outcome,
            }
        )
    return sorted(signals, key=lambda row: (row["session_date"], row["signal_index"]))


def backtest_limit_variant(
    signals: list[dict[str, Any]],
    sessions: dict[str, Any],
    args: argparse.Namespace,
    *,
    anchor: str,
    fill_mode: str,
    ttl_bars: int,
) -> tuple[list[Trade], list[dict[str, Any]]]:
    trades: list[Trade] = []
    details: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    daily_net_by_date: dict[str, float] = defaultdict(float)
    strategy_key = f"tqqq_limit_entry|{anchor}|{fill_mode}|ttl{ttl_bars}"
    for signal in signals:
        session_date = str(signal["session_date"])
        session = sessions[session_date]
        daily_net = daily_net_by_date[session_date]
        if daily_net <= -float(args.daily_loss_limit):
            details.append(detail_row(signal, anchor, fill_mode, ttl_bars, None, None, False, "daily_loss_stop"))
            continue
        limit_price = limit_for_anchor(session, int(signal["signal_index"]), anchor)
        fill = find_fill(session, int(signal["signal_index"]), limit_price, fill_mode, ttl_bars)
        if fill is None:
            details.append(detail_row(signal, anchor, fill_mode, ttl_bars, limit_price, None, False, "missed"))
            continue
        fill_index, entry_price = fill
        trade = simulate_filled_trade(
            session,
            signal,
            strategy_key,
            fill_index,
            entry_price,
            args,
            equity_before=equity,
            daily_net=daily_net,
        )
        if trade is None:
            details.append(detail_row(signal, anchor, fill_mode, ttl_bars, limit_price, fill_index, False, "no_shares"))
            continue
        trades.append(trade)
        equity = trade.equity_after
        daily_net_by_date[session_date] += trade.net_pnl
        row = detail_row(signal, anchor, fill_mode, ttl_bars, limit_price, fill_index, True, "filled")
        row.update(
            {
                "entry": trade.entry,
                "exit": trade.exit,
                "exit_index": trade.exit_index,
                "exit_time": trade.exit_time,
                "net_pnl": trade.net_pnl,
                "outcome": trade.outcome,
            }
        )
        details.append(row)
    return trades, details


def limit_for_anchor(session: Any, signal_index: int, anchor: str) -> float:
    close = float(session.close[signal_index])
    if anchor == "close":
        return round_cent(close)
    if anchor.startswith("close_minus_"):
        offset = float(anchor.removeprefix("close_minus_"))
        return round_cent(close - offset)
    if anchor == "vwap_or_close":
        return round_cent(min(close, float(session.vwap[signal_index])))
    if anchor.startswith("vwap_or_close_minus_"):
        offset = float(anchor.removeprefix("vwap_or_close_minus_"))
        return round_cent(min(close, float(session.vwap[signal_index])) - offset)
    raise ValueError(f"Unknown anchor {anchor}")


def find_fill(
    session: Any,
    signal_index: int,
    limit_price: float,
    fill_mode: str,
    ttl_bars: int,
) -> tuple[int, float] | None:
    first_index = signal_index + 1
    last_index = min(len(session) - 1, signal_index + max(1, ttl_bars))
    for index in range(first_index, last_index + 1):
        open_price = float(session.open[index])
        low_price = float(session.low[index])
        if fill_mode == "touch":
            if low_price <= limit_price:
                return index, limit_price
        elif fill_mode == "through_0.01":
            if low_price <= limit_price - 0.01:
                return index, limit_price
        elif fill_mode == "open_only":
            if open_price <= limit_price:
                return index, min(open_price, limit_price)
        else:
            raise ValueError(f"Unknown fill mode {fill_mode}")
    return None


def simulate_filled_trade(
    session: Any,
    signal: dict[str, Any],
    strategy_key: str,
    fill_index: int,
    entry: float,
    args: argparse.Namespace,
    *,
    equity_before: float,
    daily_net: float,
) -> Trade | None:
    commission_side = float(args.commission_per_share_side)
    commission_per_share = 2 * commission_side
    stop_distance = float(args.stop)
    remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net)
    max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(entry + commission_side, 1e-9))
    shares = max(0, min(max_risk_shares, max_capital_shares))
    if shares <= 0:
        return None

    target = round_cent(entry + float(args.target))
    stop = round_cent(entry - stop_distance)
    max_exit_index = min(len(session) - 1, fill_index + int(args.max_hold))
    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"
    mfe = 0.0
    for index in range(fill_index, max_exit_index + 1):
        age = index - fill_index
        open_price = float(session.open[index])
        high = float(session.high[index])
        low = float(session.low[index])
        close = float(session.close[index])
        if index > fill_index and open_price <= stop:
            exit_index = index
            exit_price = open_price
            outcome = "stop_gap_open"
            break
        mfe = max(mfe, high - entry)
        stop_hit = low <= stop
        target_hit = high >= target
        if stop_hit and target_hit:
            exit_index = index
            exit_price = stop
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = stop
            outcome = "stop"
            break
        if target_hit:
            exit_index = index
            exit_price = target
            outcome = "target"
            break
        if (
            0 < int(args.profit_age) < int(args.max_hold)
            and age >= int(args.profit_age)
            and close - entry >= float(args.profit_min_gross)
        ):
            exit_index = index
            exit_price = close
            outcome = "profit_checkpoint_exit"
            break

    gross_per_share = exit_price - entry
    net_per_share = gross_per_share - commission_per_share
    net_pnl = net_per_share * shares
    return Trade(
        strategy_key=strategy_key,
        session_date=str(signal["session_date"]),
        motif=str(signal["motif"]),
        side=str(signal["side"]),
        entry_index=fill_index,
        exit_index=exit_index,
        entry_time=session.timestamp[fill_index],
        exit_time=session.timestamp[exit_index],
        entry=round(entry, 6),
        exit=round(exit_price, 6),
        stop=round(stop, 6),
        target=round(target, 6),
        gross_per_share=round(gross_per_share, 6),
        commission_per_share=round(commission_per_share, 6),
        net_per_share=round(net_per_share, 6),
        shares=shares,
        notional=round(entry * shares, 2),
        equity_before=round(equity_before, 6),
        equity_after=round(equity_before + net_pnl, 6),
        net_pnl=round(net_pnl, 6),
        outcome=outcome,
        hold_minutes=max(0, exit_index - fill_index),
    )


def detail_row(
    signal: dict[str, Any],
    anchor: str,
    fill_mode: str,
    ttl_bars: int,
    limit_price: float | None,
    fill_index: int | None,
    filled: bool,
    status: str,
) -> dict[str, Any]:
    return {
        "session_date": signal["session_date"],
        "signal_index": signal["signal_index"],
        "base_entry_index": signal["base_entry_index"],
        "anchor": anchor,
        "fill_mode": fill_mode,
        "ttl_bars": ttl_bars,
        "limit_price": limit_price if limit_price is not None else "",
        "filled": filled,
        "status": status,
        "fill_index": fill_index if fill_index is not None else "",
        "original_entry": signal["original_entry"],
        "original_net_pnl": signal["original_net_pnl"],
        "original_outcome": signal["original_outcome"],
    }


def summarize(trades: list[Trade], split_date: str, recent_start: date) -> dict[str, Any]:
    return {
        "all": summarize_subset(trades),
        "validation": summarize_subset([trade for trade in trades if trade.session_date >= split_date]),
        "recent": summarize_subset([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]),
    }


def summarize_subset(trades: list[Trade]) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "total_net_pnl": 0.0,
            "worst_day": 0.0,
            "time_exit_pct": 0.0,
            "avg_net_pnl": 0.0,
            "profit_factor": 0.0,
            "outcomes": {},
        }
    wins = [trade.net_pnl for trade in trades if trade.net_pnl > 0]
    losses = [trade.net_pnl for trade in trades if trade.net_pnl <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = -sum(losses) / len(losses) if losses else 0.0
    payoff_ratio = avg_win / avg_loss if avg_loss else (999999.0 if wins else 0.0)
    gross_loss = -sum(losses)
    daily: dict[str, float] = defaultdict(float)
    outcomes = Counter(trade.outcome for trade in trades)
    for trade in trades:
        daily[trade.session_date] += trade.net_pnl
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "payoff_ratio": payoff_ratio,
        "total_net_pnl": sum(trade.net_pnl for trade in trades),
        "worst_day": min([0.0, *daily.values()]) if daily else 0.0,
        "time_exit_pct": outcomes.get("time_exit", 0) / len(trades),
        "avg_net_pnl": sum(trade.net_pnl for trade in trades) / len(trades),
        "profit_factor": sum(wins) / gross_loss if gross_loss else (999999.0 if wins else 0.0),
        "outcomes": dict(outcomes),
    }


def flatten_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for scope, subset in metrics.items():
        for key, value in subset.items():
            if key == "outcomes":
                row[f"{scope}_outcomes"] = json.dumps(value, sort_keys=True)
                for outcome, count in value.items():
                    row[f"{scope}_{outcome}_exits"] = count
            else:
                row[f"{scope}_{key}"] = value
    return row


def with_goal_checks(row: dict[str, Any]) -> dict[str, Any]:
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
    return {**row, **checks, "goal_shape_pass": all(checks.values())}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("goal_shape_pass", False)),
        float(row.get("all_total_net_pnl", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("fill_rate", 0.0)),
        -float(row.get("all_time_exit_pct", 0.0)),
    )


def write_report(path: Path, args: argparse.Namespace, rows: list[dict[str, Any]], split_date: str, recent_start: date) -> None:
    top = rows[:12]
    lines = [
        "# TQQQ Limit Entry Execution Probe",
        "",
        f"- base trades: `{args.base_trades}`",
        f"- data: `{args.data}`",
        f"- split date: {split_date}",
        f"- recent start: {recent_start.isoformat()}",
        f"- target/stop/hold: ${args.target:.2f} / ${args.stop:.2f} / {args.max_hold}m",
        f"- profit checkpoint: age {args.profit_age}m, gross >= ${args.profit_min_gross:.2f}",
        "",
        "## Top Rows",
        "",
        "| entry rule | fill | win | payoff | net PnL | recent PnL | time exit | goal |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in top:
        lines.append(
            "| "
            f"{row['entry_rule']} | "
            f"{float(row['fill_rate']):.1%} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"{float(row['all_payoff_ratio']):.2f} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"{float(row['all_time_exit_pct']):.1%} | "
            f"{'pass' if row['goal_shape_pass'] else 'fail'} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `touch`: fills when any later low touches the limit within the TTL.",
            "- `through_0.01`: requires the low to trade one cent through the limit before assuming queue fill.",
            "- `open_only`: fills only if a later bar opens at or below the limit; fill price is the open if better than the limit.",
            "- Missed trades are treated as no position and zero PnL.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_rule_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def safe_file_stem(value: str) -> str:
    return (
        value.replace("|", "_")
        .replace(".", "p")
        .replace("-", "m")
        .replace("+", "p")
        .replace("/", "_")
    )


if __name__ == "__main__":
    raise SystemExit(main())
