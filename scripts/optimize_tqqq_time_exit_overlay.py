from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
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

from nugget.strategy_research import load_rth_sessions  # noqa: E402
from mine_tqqq_scalps import Trade, round_cent, validation_split_date, write_rows, write_trades  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_IN_DIR = ROOT_DIR / "data/research/tqqq_quota_regime_ml_single"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_time_exit_optimization"


@dataclass(frozen=True)
class ExitSpec:
    trail_trigger: float
    trail_distance: float
    trail_min_age: int
    stall_age: int
    stall_max_gross: float
    stall_max_mfe: float
    trail_lock: float = 0.0
    profit_age: int = 0
    profit_min_gross: float = 999.0
    target: float = 1.50
    stop: float = 0.80
    max_hold: int = 55

    @property
    def key(self) -> str:
        base = (
            f"tt{self.trail_trigger:.2f}_td{self.trail_distance:.2f}_ta{self.trail_min_age}_"
            f"sa{self.stall_age}_sg{self.stall_max_gross:.2f}_sm{self.stall_max_mfe:.2f}"
        )
        if self.trail_lock > 0:
            base += f"_tl{self.trail_lock:.2f}"
        if self.profit_age > 0:
            base += f"_pa{self.profit_age}_pg{self.profit_min_gross:.2f}"
        return base


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Search TQQQ quota-regime exit overlays that reduce time exits without degrading core metrics."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--selection", default="top2_floor0.00")
    parser.add_argument("--gate-feature", default="qqq_ret_std_30")
    parser.add_argument("--gate-quantile", type=float, default=0.95)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--min-all-trades", type=int, default=200)
    parser.add_argument("--min-validation-trades", type=int, default=60)
    parser.add_argument("--max-time-exit-pct", type=float, default=0.20)
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--spec-set", choices=("coarse", "profit"), default="coarse")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    baseline_trades = read_trades(args.in_dir / "top_trades.csv")
    baseline = summarize(baseline_trades, split_date, recent_start)

    selected = pd.read_csv(args.in_dir / "selected_signals.csv")
    gate_threshold = find_gate_threshold(args.in_dir / "candidates.csv", args.selection, args.gate_feature, args.gate_quantile)
    selected = selected[
        selected["selection"].eq(args.selection) & selected[args.gate_feature].le(gate_threshold)
    ].copy()
    selected = selected.sort_values(["session_date", "entry_index"]).reset_index(drop=True)
    selected["motif"] = "quota_regime_ml_exit_overlay"
    selected["variant"] = f"{args.selection}_{args.gate_feature}_q{args.gate_quantile:.2f}"
    grouped_signals = group_signal_records(selected)

    specs = build_exit_specs(args.spec_set)
    rows: list[dict[str, Any]] = []
    best_goal_row: dict[str, Any] | None = None
    best_goal_trades: list[Trade] = []
    best_row: dict[str, Any] | None = None
    best_trades: list[Trade] = []

    for index, spec in enumerate(specs, start=1):
        if index == 1 or (args.progress_every and index % args.progress_every == 0):
            print(f"exit overlay {index}/{len(specs)} {spec.key}", flush=True)
        trades = backtest_overlay(
            grouped_signals,
            sessions,
            spec,
            initial_capital=args.initial_capital,
            commission_side=args.commission_per_share_side,
            daily_loss_limit=args.daily_loss_limit,
            max_trades_per_day=args.max_trades_per_day,
        )
        metrics = summarize(trades, split_date, recent_start)
        row = {
            "spec_key": spec.key,
            **asdict(spec),
            **flatten_metrics(metrics),
        }
        row.update(pass_flags(row, baseline, args))
        rows.append(row)
        if best_row is None or sort_key(row) > sort_key(best_row):
            best_row = row
            best_trades = trades
        if row["goal_pass"] and (best_goal_row is None or goal_sort_key(row) > goal_sort_key(best_goal_row)):
            best_goal_row = row
            best_goal_trades = trades

    rows.sort(key=sort_key, reverse=True)
    pd.DataFrame(rows).to_csv(args.out_dir / "overlay_grid.csv", index=False)
    if best_trades:
        write_trades(args.out_dir / "overlay_best_trades.csv", best_trades)
    if best_goal_trades:
        write_trades(args.out_dir / "overlay_goal_trades.csv", best_goal_trades)

    summary = {
        "data": str(args.data),
        "in_dir": str(args.in_dir),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "selection": args.selection,
        "gate_feature": args.gate_feature,
        "gate_quantile": args.gate_quantile,
        "gate_threshold": gate_threshold,
        "selected_signals": len(selected),
        "tested_specs": len(specs),
        "spec_set": args.spec_set,
        "baseline": baseline,
        "goal_specs": sum(1 for row in rows if row["goal_pass"]),
        "pass_baseline_specs": sum(1 for row in rows if row["pass_baseline"]),
        "best_row": best_row,
        "best_goal_row": best_goal_row,
        "outputs": {
            "grid": str(args.out_dir / "overlay_grid.csv"),
            "best_trades": str(args.out_dir / "overlay_best_trades.csv"),
            "goal_trades": str(args.out_dir / "overlay_goal_trades.csv"),
            "report": str(args.out_dir / "overlay_report.md"),
        },
    }
    (args.out_dir / "overlay_summary.json").write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n")
    write_report(args.out_dir / "overlay_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_exit_specs(spec_set: str) -> list[ExitSpec]:
    specs: list[ExitSpec] = []
    if spec_set == "profit":
        for (
            trail_trigger,
            trail_distance,
            trail_min_age,
            stall_age,
            stall_max_gross,
            stall_max_mfe,
            profit_age,
            profit_min_gross,
        ) in product(
            (0.20, 0.25, 0.30),
            (0.22, 0.25, 0.30),
            (21, 30),
            (30, 40, 45),
            (0.00, 0.05, 0.10, 0.15),
            (0.18, 0.25, 0.35, 0.50),
            (34, 40, 45, 50, 52),
            (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35),
        ):
            specs.append(
                ExitSpec(
                    trail_trigger=trail_trigger,
                    trail_distance=trail_distance,
                    trail_min_age=trail_min_age,
                    stall_age=stall_age,
                    stall_max_gross=stall_max_gross,
                    stall_max_mfe=stall_max_mfe,
                    trail_lock=0.0,
                    profit_age=profit_age,
                    profit_min_gross=profit_min_gross,
                )
            )
        return specs

    for trail_trigger, trail_distance, trail_min_age, stall_age, stall_max_gross, stall_max_mfe in product(
        (0.18, 0.20, 0.25, 0.30, 0.40),
        (0.18, 0.22, 0.25, 0.30, 0.35),
        (8, 13, 21, 30),
        (13, 21, 30, 40, 45),
        (-0.10, -0.05, 0.00, 0.05, 0.10, 0.15),
        (0.12, 0.18, 0.25, 0.35, 0.50),
    ):
        if stall_age >= 55:
            continue
        specs.append(
            ExitSpec(
                trail_trigger=trail_trigger,
                trail_distance=trail_distance,
                trail_min_age=trail_min_age,
                stall_age=stall_age,
                stall_max_gross=stall_max_gross,
                stall_max_mfe=stall_max_mfe,
                trail_lock=0.0,
            )
        )
    return specs


def find_gate_threshold(candidates_path: Path, selection: str, feature: str, quantile: float) -> float:
    candidates = pd.read_csv(candidates_path)
    pattern = re.compile(rf"{re.escape(feature)}_le_([0-9.eE+-]+)_q{quantile:.2f}")
    matches: list[float] = []
    for key in candidates["strategy_key"].astype(str):
        if selection not in key:
            continue
        match = pattern.search(key)
        if match:
            matches.append(float(match.group(1)))
    if not matches:
        raise RuntimeError(f"No candidate gate found for {selection} {feature} q{quantile:.2f}")
    return matches[0]


def read_trades(path: Path) -> list[Trade]:
    frame = pd.read_csv(path)
    trades: list[Trade] = []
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


def group_signal_records(frame: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in frame.to_dict("records"):
        grouped[str(row["session_date"])].append(row)
    for session_date in grouped:
        grouped[session_date].sort(key=lambda item: (int(item["entry_index"]), str(item.get("motif", ""))))
    return dict(grouped)


def backtest_overlay(
    grouped_signals: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    spec: ExitSpec,
    *,
    initial_capital: float,
    commission_side: float,
    daily_loss_limit: float,
    max_trades_per_day: int,
) -> list[Trade]:
    trades: list[Trade] = []
    equity = float(initial_capital)
    strategy_key = (
        "quota_regime_ml|long|top2_q0.95|exit_overlay|"
        f"{spec.key}|t={spec.target:.2f}|s={spec.stop:.2f}|h={spec.max_hold}"
    )
    for session_date in sorted(grouped_signals):
        session = sessions[session_date]
        last_exit_index = -1
        daily_count = 0
        daily_net = 0.0
        for signal in grouped_signals[session_date]:
            entry_index = int(signal["entry_index"])
            if entry_index <= last_exit_index:
                continue
            if daily_net <= -daily_loss_limit:
                break
            if daily_count >= max_trades_per_day:
                break
            trade = simulate_overlay_trade(
                session,
                session_date,
                signal,
                spec,
                strategy_key,
                equity_before=equity,
                daily_net=daily_net,
                daily_loss_limit=daily_loss_limit,
                commission_side=commission_side,
            )
            if trade is None:
                continue
            trades.append(trade)
            equity = trade.equity_after
            daily_net += trade.net_pnl
            last_exit_index = trade.exit_index
            daily_count += 1
    return trades


def simulate_overlay_trade(
    session: Any,
    session_date: str,
    signal: dict[str, Any],
    spec: ExitSpec,
    strategy_key: str,
    *,
    equity_before: float,
    daily_net: float,
    daily_loss_limit: float,
    commission_side: float,
) -> Trade | None:
    entry_index = int(signal["entry_index"])
    if entry_index >= len(session):
        return None
    side = str(signal["side"])
    if side != "long":
        return None
    entry = float(session.open[entry_index])
    commission_per_share = 2 * commission_side
    remaining_daily_loss = max(0.0, daily_loss_limit + daily_net)
    max_stop_loss_per_share = spec.stop + commission_per_share
    max_risk_shares = math.floor(remaining_daily_loss / max(max_stop_loss_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(entry + commission_side, 1e-9))
    shares = max(0, min(max_capital_shares, max_risk_shares))
    if shares <= 0:
        return None

    target = round_cent(entry + spec.target)
    stop = round_cent(entry - spec.stop)
    max_exit_index = min(len(session) - 1, entry_index + spec.max_hold)
    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"
    mfe = 0.0
    trail_mfe = 0.0
    trail_stop: float | None = None

    for index in range(entry_index, max_exit_index + 1):
        age = index - entry_index
        open_price = float(session.open[index])
        high = float(session.high[index])
        low = float(session.low[index])
        close = float(session.close[index])

        if index > entry_index and open_price <= stop:
            exit_index = index
            exit_price = open_price
            outcome = "stop_gap_open"
            break

        if index > entry_index and trail_stop is not None and open_price <= trail_stop:
            exit_index = index
            exit_price = open_price
            outcome = "trail_gap_open"
            break

        mfe = max(mfe, high - entry)

        stop_hit = low <= stop
        target_hit = high >= target
        trail_hit = trail_stop is not None and low <= trail_stop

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
        if trail_hit:
            exit_index = index
            exit_price = float(trail_stop)
            outcome = "trail_exit"
            break

        if age >= spec.trail_min_age:
            trail_mfe = max(trail_mfe, high - entry)
            if trail_mfe >= spec.trail_trigger:
                candidate_trail = round_cent(entry + max(spec.trail_lock, trail_mfe - spec.trail_distance))
                trail_stop = candidate_trail if trail_stop is None else max(trail_stop, candidate_trail)

        if age >= spec.profit_age > 0 and close - entry >= spec.profit_min_gross:
            exit_index = index
            exit_price = close
            outcome = "profit_checkpoint_exit"
            break

        if age >= spec.stall_age and close - entry <= spec.stall_max_gross and mfe <= spec.stall_max_mfe:
            exit_index = index
            exit_price = close
            outcome = "stalled_exit"
            break

    gross_per_share = exit_price - entry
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
        stop=round(stop, 6),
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
            "avg_net_per_share": 0.0,
            "worst_day": 0.0,
            "time_exit_pct": 0.0,
            "outcomes": {},
        }
    wins = [trade.net_pnl for trade in trades if trade.net_pnl > 0]
    losses = [trade.net_pnl for trade in trades if trade.net_pnl <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = -sum(losses) / len(losses) if losses else 0.0
    if avg_loss:
        payoff_ratio = avg_win / avg_loss
    elif wins:
        payoff_ratio = 999999.0
    else:
        payoff_ratio = 0.0
    daily: dict[str, float] = defaultdict(float)
    outcomes = Counter(trade.outcome for trade in trades)
    for trade in trades:
        daily[trade.session_date] += trade.net_pnl
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "payoff_ratio": payoff_ratio,
        "total_net_pnl": sum(trade.net_pnl for trade in trades),
        "avg_net_per_share": sum(trade.net_per_share for trade in trades) / len(trades),
        "worst_day": min(daily.values()) if daily else 0.0,
        "time_exit_pct": outcomes.get("time_exit", 0) / len(trades),
        "outcomes": dict(outcomes),
    }


def flatten_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for prefix, subset in metrics.items():
        for key, value in subset.items():
            if key == "outcomes":
                for outcome, count in value.items():
                    row[f"{prefix}_{outcome}_exits"] = count
            else:
                row[f"{prefix}_{key}"] = value
    return row


def pass_flags(row: dict[str, Any], baseline: dict[str, Any], args: argparse.Namespace) -> dict[str, bool]:
    checks = {
        "min_all_trades": row["all_trades"] >= args.min_all_trades,
        "min_validation_trades": row["validation_trades"] >= args.min_validation_trades,
        "all_win": row["all_win_rate"] >= baseline["all"]["win_rate"],
        "all_payoff": row["all_payoff_ratio"] >= baseline["all"]["payoff_ratio"],
        "all_pnl": row["all_total_net_pnl"] >= baseline["all"]["total_net_pnl"],
        "all_worst_day": row["all_worst_day"] >= baseline["all"]["worst_day"],
        "validation_win": row["validation_win_rate"] >= baseline["validation"]["win_rate"],
        "validation_payoff": row["validation_payoff_ratio"] >= baseline["validation"]["payoff_ratio"],
        "validation_pnl": row["validation_total_net_pnl"] >= baseline["validation"]["total_net_pnl"],
        "validation_worst_day": row["validation_worst_day"] >= baseline["validation"]["worst_day"],
        "recent_win": row["recent_win_rate"] >= baseline["recent"]["win_rate"],
        "recent_payoff": row["recent_payoff_ratio"] >= baseline["recent"]["payoff_ratio"],
        "recent_pnl": row["recent_total_net_pnl"] >= baseline["recent"]["total_net_pnl"],
        "recent_worst_day": row["recent_worst_day"] >= baseline["recent"]["worst_day"],
    }
    pass_baseline = all(checks.values())
    return {
        **{f"pass_{key}": value for key, value in checks.items()},
        "pass_baseline": pass_baseline,
        "goal_pass": pass_baseline and row["all_time_exit_pct"] < args.max_time_exit_pct,
    }


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["pass_baseline"]),
        -float(row["all_time_exit_pct"]),
        float(row["all_total_net_pnl"]),
        float(row["validation_total_net_pnl"]),
        float(row["recent_total_net_pnl"]),
        float(row["all_payoff_ratio"]),
    )


def goal_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        -float(row["all_time_exit_pct"]),
        float(row["all_total_net_pnl"]),
        float(row["validation_total_net_pnl"]),
        float(row["recent_total_net_pnl"]),
        float(row["all_payoff_ratio"]),
    )


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    baseline = summary["baseline"]
    lines = [
        "# TQQQ Time-Exit Overlay Optimization",
        "",
        "## Baseline",
        "",
        metric_line("all", baseline["all"]),
        metric_line("validation", baseline["validation"]),
        metric_line("recent", baseline["recent"]),
        "",
        "## Search",
        "",
        f"- selected signals: {summary['selected_signals']}",
        f"- gate: {summary['gate_feature']} <= {summary['gate_threshold']:.9f} (q{summary['gate_quantile']:.2f})",
        f"- tested specs: {summary['tested_specs']}",
        f"- specs passing baseline: {summary['pass_baseline_specs']}",
        f"- goal specs with time_exit < 20%: {summary['goal_specs']}",
        "",
        "## Best Rows",
        "",
        "| rank | goal | pass | time exit | trades | win | payoff | net | valid win | valid payoff | valid net | recent net | spec |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for index, row in enumerate(rows[:20], start=1):
        lines.append(
            f"| {index} | {row['goal_pass']} | {row['pass_baseline']} | {row['all_time_exit_pct']:.1%} | "
            f"{row['all_trades']} | {row['all_win_rate']:.1%} | {row['all_payoff_ratio']:.2f} | "
            f"${row['all_total_net_pnl']:,.2f} | {row['validation_win_rate']:.1%} | "
            f"{row['validation_payoff_ratio']:.2f} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | `{row['spec_key']}` |"
        )
    lines.extend(
        [
            "",
            "## Risk Note",
            "",
            "A low time-exit ratio is not free. The overlay must not convert the strategy into a small-take-profit system that sells the payoff tail. Passing rows therefore require unchanged core payoff, validation metrics, and recent P/L.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def metric_line(label: str, metrics: dict[str, Any]) -> str:
    return (
        f"- {label}: trades {metrics['trades']}, win {metrics['win_rate']:.1%}, "
        f"payoff {metrics['payoff_ratio']:.2f}, net ${metrics['total_net_pnl']:,.2f}, "
        f"worst day ${metrics['worst_day']:,.2f}, time_exit {metrics['time_exit_pct']:.1%}"
    )


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
