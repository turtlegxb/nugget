from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
from dataclasses import asdict
from datetime import date, timedelta
from itertools import product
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

from nugget.strategy_research import RTH_START_MINUTE, load_rth_sessions  # noqa: E402
from mine_tqqq_scalps import (  # noqa: E402
    Trade,
    apply_filter_set,
    build_signals,
    group_signals,
    parse_filter_set,
    round_cent,
    select_base_group,
    summarize,
    to_native,
    validation_split_date,
    write_rows,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_path_managed_scalps"
DEFAULT_SEED_GLOB = ROOT_DIR / "data/research/**/tqqq_scalp_candidates.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine path-managed TQQQ scalp exits from high-win entry seeds.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed-glob", default=str(DEFAULT_SEED_GLOB))
    parser.add_argument("--signals-path", type=Path)
    parser.add_argument("--reuse-signals", action="store_true")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--min-signals", type=int, default=200)
    parser.add_argument("--min-all-trades", type=int, default=200)
    parser.add_argument("--min-validation-trades", type=int, default=60)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-payoff-ratio", type=float, default=1.0)
    parser.add_argument("--entry-cutoff-minute", type=int, default=RTH_START_MINUTE + 180)
    parser.add_argument("--top-seeds", type=int, default=60)
    parser.add_argument("--limit-exits", type=int, default=0)
    parser.add_argument("--include-bar-probe", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    signals_path = args.signals_path or args.out_dir / "tqqq_path_signals.csv"
    if args.reuse_signals and signals_path.exists():
        signals = pd.read_csv(signals_path)
    else:
        signals = build_signals(
            sessions,
            entry_cutoff_minute=args.entry_cutoff_minute,
            include_bar_probe=args.include_bar_probe,
        )
        signals.to_csv(signals_path, index=False)

    seed_specs = load_seed_specs(args.seed_glob, top_n=args.top_seeds, min_signals=args.min_signals)
    exit_specs = build_exit_specs(args.commission_per_share_side)
    if args.limit_exits > 0:
        exit_specs = evenly_sample(exit_specs, args.limit_exits)

    rows: list[dict[str, Any]] = []
    best_trades: list[Trade] = []
    best_key: tuple[Any, ...] | None = None
    total = max(1, len(seed_specs) * len(exit_specs))
    evaluated = 0
    skipped = 0

    for seed_index, seed in enumerate(seed_specs, start=1):
        base = {"motif": seed["motif"], "side": seed["side"], "variant": seed["variant"]}
        try:
            selected = apply_filter_set(select_base_group(signals, base), parse_filter_set(seed["filter_spec"]))
        except KeyError:
            skipped += len(exit_specs)
            continue
        if len(selected) < args.min_signals:
            skipped += len(exit_specs)
            continue
        grouped = group_signals(selected)
        for exit_spec in exit_specs:
            evaluated += 1
            if evaluated == 1 or evaluated % 5000 == 0:
                print(
                    f"TQQQ path-managed {evaluated}/{total} seed {seed_index}/{len(seed_specs)} "
                    f"signals={len(selected)}",
                    flush=True,
                )
            candidate = {
                **base,
                **exit_spec,
                "filter_spec": seed["filter_spec"],
                "signal_count": int(len(selected)),
                "initial_capital": args.initial_capital,
                "commission_per_share_side": args.commission_per_share_side,
                "round_trip_commission_per_share": 2 * args.commission_per_share_side,
                "daily_loss_limit": args.daily_loss_limit,
                "max_trades_per_day": args.max_trades_per_day,
                "seed_source": seed["source"],
                "seed_strategy_key": seed["strategy_key"],
            }
            strategy_key = strategy_key_for(candidate)
            trades = backtest_path_candidate(grouped, sessions, candidate, strategy_key=strategy_key)
            row = candidate_row(candidate, trades, split_date, recent_start, args, strategy_key)
            rows.append(row)
            key = candidate_sort_key(row)
            if best_key is None or key > best_key:
                best_key = key
                best_trades = trades

    rows.sort(key=candidate_sort_key, reverse=True)
    candidates_path = args.out_dir / "tqqq_path_managed_candidates.csv"
    write_rows(candidates_path, rows)
    top_trades_path = args.out_dir / "tqqq_path_managed_top_trades.csv"
    if best_trades:
        write_rows(top_trades_path, [asdict(trade) for trade in best_trades])

    summary = {
        "data": str(args.data),
        "signals": str(signals_path),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "seed_specs": len(seed_specs),
        "exit_specs": len(exit_specs),
        "tested_candidates": len(rows),
        "skipped_candidates": skipped,
        "formal_passes": sum(1 for row in rows if row["formal_pass"]),
        "goal_shape_passes": sum(
            1
            for row in rows
            if row["all_trades"] > args.min_all_trades
            and row["all_win_rate"] > args.target_win_rate
            and row["all_payoff_ratio"] > args.target_payoff_ratio
            and row["all_worst_day"] >= -args.daily_loss_limit - 1e-6
        ),
        "target": {
            "initial_capital": args.initial_capital,
            "daily_loss_limit": args.daily_loss_limit,
            "commission_per_share_side": args.commission_per_share_side,
            "max_trades_per_day": args.max_trades_per_day,
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_payoff_ratio": args.target_payoff_ratio,
        },
        "top_candidates": rows[:20],
        "output_files": {
            "candidates": str(candidates_path),
            "top_trades": str(top_trades_path),
            "report": str(args.out_dir / "tqqq_path_managed_report.md"),
        },
    }
    summary_path = args.out_dir / "tqqq_path_managed_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_dir / "tqqq_path_managed_report.md", summary, best_trades)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_seed_specs(seed_glob: str, *, top_n: int, min_signals: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pattern = seed_glob
    if not Path(pattern).is_absolute():
        pattern = str(ROOT_DIR / pattern)
    for path_raw in sorted(glob.glob(pattern, recursive=True)):
        path = Path(path_raw)
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        required = {"strategy_key", "motif", "side", "variant", "filter_spec", "signal_count", "all_trades", "all_win_rate"}
        if not required.issubset(frame.columns):
            continue
        frame = frame.copy()
        frame["source"] = str(path)
        frame = frame[frame["signal_count"].fillna(0) >= min_signals]
        frame = frame[frame["all_trades"].fillna(0) > 150]
        if frame.empty:
            continue
        if "all_payoff_ratio" not in frame and "all_payoff_ratio_per_share" in frame:
            frame["all_payoff_ratio"] = frame["all_payoff_ratio_per_share"]
        frame["seed_rank_score"] = (
            frame["all_win_rate"].fillna(0) * 10
            + frame.get("validation_win_rate", pd.Series(0, index=frame.index)).fillna(0) * 4
            + frame.get("recent_win_rate", pd.Series(0, index=frame.index)).fillna(0)
            + frame.get("all_payoff_ratio", pd.Series(0, index=frame.index)).fillna(0)
            + (frame["all_trades"].fillna(0).clip(upper=800) / 800.0)
        )
        rows.extend(frame.to_dict("records"))
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in sorted(rows, key=lambda item: float(item.get("seed_rank_score", 0.0)), reverse=True):
        key = (str(row["motif"]), str(row["side"]), str(row["variant"]), str(row["filter_spec"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
        if len(deduped) >= top_n:
            break
    return deduped


def build_exit_specs(commission_side: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fail_specs = [(0, 0.0), (2, 0.08), (3, 0.08), (3, 0.12), (5, 0.12), (5, 0.18)]
    lock_specs = [(0.0, 0.0), (0.25, 0.04), (0.35, 0.08), (0.50, 0.12)]
    trail_specs = [(0.0, 0.0), (0.45, 0.22), (0.60, 0.30), (0.80, 0.40)]
    for target, stop, hold, fail, lock, trail in product(
        (0.35, 0.50, 0.65, 0.80, 1.00, 1.25),
        (0.18, 0.25, 0.30, 0.40, 0.50),
        (8, 13, 21, 34),
        fail_specs,
        lock_specs,
        trail_specs,
    ):
        fail_minutes, fail_favorable = fail
        lock_trigger, lock_profit = lock
        trail_start, trail_distance = trail
        if lock_trigger and lock_profit + 0.02 >= lock_trigger:
            continue
        if trail_start and trail_distance >= trail_start:
            continue
        static_target_payoff = (target - 2 * commission_side) / max(stop + 2 * commission_side, 1e-9)
        if static_target_payoff <= 1.0 and not (fail_minutes or lock_trigger or trail_start):
            continue
        rows.append(
            {
                "target_per_share": target,
                "stop_per_share": stop,
                "max_hold_minutes": hold,
                "failure_exit_minutes": fail_minutes,
                "failure_min_favorable": fail_favorable,
                "lock_trigger": lock_trigger,
                "lock_profit": lock_profit,
                "trail_start": trail_start,
                "trail_distance": trail_distance,
                "static_target_payoff_ratio": static_target_payoff,
            }
        )
    rows.sort(
        key=lambda row: (
            row["target_per_share"] / row["stop_per_share"],
            -row["stop_per_share"],
            row["max_hold_minutes"],
            row["failure_exit_minutes"],
            row["lock_trigger"],
            row["trail_start"],
        ),
        reverse=True,
    )
    return rows


def evenly_sample(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    if limit == 1:
        return [rows[0]]
    last = len(rows) - 1
    sampled: list[dict[str, Any]] = []
    used: set[int] = set()
    for item in range(limit):
        index = round(item * last / (limit - 1))
        if index in used:
            continue
        used.add(index)
        sampled.append(rows[index])
    return sampled


def backtest_path_candidate(
    grouped: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    candidate: dict[str, Any],
    *,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    equity = float(candidate["initial_capital"])
    max_trades_per_day = int(candidate["max_trades_per_day"])
    daily_loss_limit = float(candidate["daily_loss_limit"])
    for session_date in sorted(grouped):
        session = sessions[session_date]
        last_exit_index = -1
        daily_net = 0.0
        daily_count = 0
        for signal in grouped[session_date]:
            entry_index = int(signal["entry_index"])
            if entry_index <= last_exit_index:
                continue
            if daily_net <= -daily_loss_limit:
                break
            if daily_count >= max_trades_per_day:
                break
            trade = simulate_path_trade(
                session,
                session_date,
                signal,
                candidate,
                strategy_key,
                equity_before=equity,
                daily_net=daily_net,
            )
            if trade is None:
                continue
            trades.append(trade)
            equity = trade.equity_after
            daily_net += trade.net_pnl
            daily_count += 1
            last_exit_index = trade.exit_index
    return trades


def simulate_path_trade(
    session: Any,
    session_date: str,
    signal: dict[str, Any],
    candidate: dict[str, Any],
    strategy_key: str,
    *,
    equity_before: float,
    daily_net: float,
) -> Trade | None:
    entry_index = int(signal["entry_index"])
    if entry_index >= len(session):
        return None
    side = str(signal["side"])
    entry = float(session.open[entry_index])
    commission_side = float(candidate["commission_per_share_side"])
    commission_per_share = 2 * commission_side
    daily_loss_limit = float(candidate["daily_loss_limit"])
    stop_distance = float(candidate["stop_per_share"])
    remaining_daily_loss = max(0.0, daily_loss_limit + daily_net)
    max_stop_loss_per_share = stop_distance + commission_per_share
    max_risk_shares = math.floor(remaining_daily_loss / max(max_stop_loss_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(entry + commission_side, 1e-9))
    shares = max(0, min(max_capital_shares, max_risk_shares))
    if shares <= 0:
        return None

    target_distance = float(candidate["target_per_share"])
    max_exit_index = min(len(session) - 1, entry_index + int(candidate["max_hold_minutes"]))
    failure_minutes = int(candidate["failure_exit_minutes"])
    failure_min_favorable = float(candidate["failure_min_favorable"])
    lock_trigger = float(candidate["lock_trigger"])
    lock_profit = float(candidate["lock_profit"])
    trail_start = float(candidate["trail_start"])
    trail_distance = float(candidate["trail_distance"])

    if side == "long":
        initial_stop = round_cent(entry - stop_distance)
        target = round_cent(entry + target_distance)
    else:
        initial_stop = round_cent(entry + stop_distance)
        target = round_cent(entry - target_distance)
    active_stop = initial_stop
    best_favorable = 0.0
    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"

    for index in range(entry_index, max_exit_index + 1):
        open_price = float(session.open[index])
        if index > entry_index:
            if side == "long" and open_price <= active_stop:
                exit_index = index
                exit_price = open_price
                outcome = "stop_gap_open"
                break
            if side == "short" and open_price >= active_stop:
                exit_index = index
                exit_price = open_price
                outcome = "stop_gap_open"
                break

        if side == "long":
            stop_hit = float(session.low[index]) <= active_stop
            target_hit = float(session.high[index]) >= target
        else:
            stop_hit = float(session.high[index]) >= active_stop
            target_hit = float(session.low[index]) <= target
        if stop_hit and target_hit:
            exit_index = index
            exit_price = active_stop
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = active_stop
            outcome = "stop"
            break
        if target_hit:
            exit_index = index
            exit_price = target
            outcome = "target"
            break

        if failure_minutes and index >= entry_index + failure_minutes and best_favorable < failure_min_favorable:
            exit_index = index
            exit_price = float(session.close[index])
            outcome = "failure_time_exit"
            break

        if side == "long":
            favorable = max(0.0, float(session.high[index]) - entry)
        else:
            favorable = max(0.0, entry - float(session.low[index]))
        best_favorable = max(best_favorable, favorable)

        next_stop = active_stop
        if lock_trigger and best_favorable >= lock_trigger:
            next_stop = max(next_stop, round_cent(entry + lock_profit)) if side == "long" else min(next_stop, round_cent(entry - lock_profit))
        if trail_start and best_favorable >= trail_start:
            if side == "long":
                next_stop = max(next_stop, round_cent(entry + best_favorable - trail_distance))
            else:
                next_stop = min(next_stop, round_cent(entry - best_favorable + trail_distance))
        active_stop = next_stop

    gross_per_share = exit_price - entry if side == "long" else entry - exit_price
    net_per_share = gross_per_share - commission_per_share
    net_pnl = net_per_share * shares
    equity_after = equity_before + net_pnl
    return Trade(
        strategy_key=strategy_key,
        session_date=session_date,
        motif=str(signal["motif"]),
        side=side,
        entry_index=entry_index,
        exit_index=exit_index,
        entry_time=session.timestamp[entry_index],
        exit_time=session.timestamp[exit_index],
        entry=round(entry, 6),
        exit=round(exit_price, 6),
        stop=round(active_stop, 6),
        target=round(target, 6),
        gross_per_share=round(gross_per_share, 6),
        commission_per_share=round(commission_per_share, 6),
        net_per_share=round(net_per_share, 6),
        shares=shares,
        notional=round(entry * shares, 2),
        equity_before=round(equity_before, 6),
        equity_after=round(equity_after, 6),
        net_pnl=round(net_pnl, 6),
        outcome=outcome,
        hold_minutes=max(0, exit_index - entry_index),
    )


def candidate_row(
    candidate: dict[str, Any],
    trades: list[Trade],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
    strategy_key: str,
) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
    recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
    formal_pass = (
        all_metrics["trades"] > args.min_all_trades
        and validation_metrics["trades"] >= args.min_validation_trades
        and all_metrics["win_rate"] > args.target_win_rate
        and validation_metrics["win_rate"] > args.target_win_rate
        and all_metrics["payoff_ratio"] > args.target_payoff_ratio
        and validation_metrics["payoff_ratio"] > args.target_payoff_ratio
        and all_metrics["worst_day"] >= -args.daily_loss_limit - 1e-6
        and validation_metrics["worst_day"] >= -args.daily_loss_limit - 1e-6
        and all_metrics["avg_net_per_share"] > 0
        and validation_metrics["avg_net_per_share"] > 0
        and all_metrics["return_pct"] > 0
        and validation_metrics["total_net_pnl"] > 0
    )
    row = {
        "strategy_key": strategy_key,
        "formal_pass": formal_pass,
        "motif": candidate["motif"],
        "side": candidate["side"],
        "variant": candidate["variant"],
        "filter_spec": candidate["filter_spec"],
        "signal_count": candidate["signal_count"],
        "target_per_share": candidate["target_per_share"],
        "stop_per_share": candidate["stop_per_share"],
        "max_hold_minutes": candidate["max_hold_minutes"],
        "failure_exit_minutes": candidate["failure_exit_minutes"],
        "failure_min_favorable": candidate["failure_min_favorable"],
        "lock_trigger": candidate["lock_trigger"],
        "lock_profit": candidate["lock_profit"],
        "trail_start": candidate["trail_start"],
        "trail_distance": candidate["trail_distance"],
        "static_target_payoff_ratio": candidate["static_target_payoff_ratio"],
        "initial_capital": candidate["initial_capital"],
        "commission_per_share_side": candidate["commission_per_share_side"],
        "round_trip_commission_per_share": candidate["round_trip_commission_per_share"],
        "daily_loss_limit": candidate["daily_loss_limit"],
        "max_trades_per_day": candidate["max_trades_per_day"],
        "seed_source": candidate["seed_source"],
        "seed_strategy_key": candidate["seed_strategy_key"],
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    return row


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    enough_sample = row["all_trades"] > 200 and row["validation_trades"] >= 60
    goal_shape = (
        row["all_trades"] > 200
        and row["all_win_rate"] > 0.60
        and row["all_payoff_ratio"] > 1.0
        and row["all_worst_day"] >= -500.0
    )
    return (
        bool(row["formal_pass"]),
        goal_shape,
        enough_sample,
        row["all_win_rate"],
        row["all_payoff_ratio"],
        row["validation_win_rate"],
        row["validation_payoff_ratio"],
        row["all_total_net_pnl"],
        row["validation_total_net_pnl"],
        row["all_trades"],
        row["all_worst_day"],
    )


def strategy_key_for(candidate: dict[str, Any]) -> str:
    return (
        f"path_mgmt|{candidate['motif']}|{candidate['side']}|{candidate['variant']}|{candidate['filter_spec']}|"
        f"t={candidate['target_per_share']:.2f}|s={candidate['stop_per_share']:.2f}|h={int(candidate['max_hold_minutes'])}|"
        f"fail={int(candidate['failure_exit_minutes'])}:{candidate['failure_min_favorable']:.2f}|"
        f"lock={candidate['lock_trigger']:.2f}:{candidate['lock_profit']:.2f}|"
        f"trail={candidate['trail_start']:.2f}:{candidate['trail_distance']:.2f}"
    )


def write_report(path: Path, summary: dict[str, Any], trades: list[Trade]) -> None:
    lines = [
        "# TQQQ Path-Managed Scalp Research",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- seeds: {summary['seed_specs']}; exit specs: {summary['exit_specs']}; candidates: {summary['tested_candidates']}",
        f"- formal passes: {summary['formal_passes']}; goal shape passes: {summary['goal_shape_passes']}",
        "",
        "## Top Candidates",
        "",
    ]
    top = summary["top_candidates"][:12]
    if top:
        lines.append("| rank | pass | strategy | trades | win | payoff | net | worst day | valid trades | valid win | valid payoff | valid net |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for idx, row in enumerate(top, start=1):
            lines.append(
                f"| {idx} | {row['formal_pass']} | `{row['strategy_key']}` | {row['all_trades']} | "
                f"{row['all_win_rate']:.1%} | {row['all_payoff_ratio']:.2f} | "
                f"${row['all_total_net_pnl']:,.2f} | ${row['all_worst_day']:,.2f} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"{row['validation_payoff_ratio']:.2f} | ${row['validation_total_net_pnl']:,.2f} |"
            )
    else:
        lines.append("No candidates were evaluated.")
    if trades:
        metrics = summarize(trades)
        lines.extend(
            [
                "",
                "## Current Top Path",
                "",
                f"- trades: {metrics['trades']}, win: {metrics['win_rate']:.1%}, payoff: {metrics['payoff_ratio']:.2f}",
                f"- total net: ${metrics['total_net_pnl']:.2f}, worst day: ${metrics['worst_day']:.2f}",
                f"- avg hold: {metrics['avg_hold_minutes']:.2f} minutes, return: {metrics['return_pct']:.2%}",
            ]
        )
    lines.extend(
        [
            "",
            "## Risk Note",
            "",
            "Path-managed exits are stopping-time products. A 1-minute OHLC replay cannot prove queue priority or intrabar order, so same-bar conflicts are scored stop-first and trailing/lock updates only affect later bars.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
