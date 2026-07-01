from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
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
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_cutoff_exit_optimization"
DEFAULT_TOUCH_ENTRIES = (
    ROOT_DIR / "data/research/tqqq_limit_entry_cutoff/close_touch_ttl3_1515_0p00_trades.csv"
)
DEFAULT_THROUGH_ENTRIES = (
    ROOT_DIR / "data/research/tqqq_limit_entry_cutoff/close_through_0p01_ttl3_1515_0p00_trades.csv"
)


@dataclass(frozen=True)
class ExitSpec:
    target: float
    stop: float
    max_hold: int
    profit_age: int
    profit_min_gross: float
    protect_trigger: float
    protect_lock: float
    trail_distance: float

    @property
    def has_protection(self) -> bool:
        return self.protect_trigger < 900.0

    @property
    def has_trail(self) -> bool:
        return self.trail_distance < 900.0

    @property
    def has_checkpoint(self) -> bool:
        return self.profit_age < 900

    def key(self) -> str:
        return (
            f"t{self.target:.2f}_s{self.stop:.2f}_h{self.max_hold}"
            f"_pa{self.profit_age}_pg{self.profit_min_gross:.2f}"
            f"_pt{self.protect_trigger:.2f}_pl{self.protect_lock:.2f}_tr{self.trail_distance:.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optimize the exit layer after fixed TQQQ limit entry plus 15:15 ET cutoff."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--touch-entries", type=Path, default=DEFAULT_TOUCH_ENTRIES)
    parser.add_argument("--through-entries", type=Path, default=DEFAULT_THROUGH_ENTRIES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--adverse-cents", default="0,0.03")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    adverse_values = parse_float_csv(args.adverse_cents)
    specs = build_exit_specs()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inputs = [
        ("close_touch_ttl3_cutoff1515", args.touch_entries),
        ("close_through_0p01_ttl3_cutoff1515", args.through_entries),
    ]
    rows: list[dict[str, Any]] = []
    entries_by_case: dict[str, list[dict[str, Any]]] = {}
    for entry_case, path in inputs:
        entries = read_entries(path)
        entries_by_case[entry_case] = entries
        for index, spec in enumerate(specs, start=1):
            if index == 1 or index % 1000 == 0:
                print(f"{entry_case}: exit spec {index}/{len(specs)}", flush=True)
            raw_events = simulate_raw_events(entries, sessions, spec)
            for adverse in adverse_values:
                trades = price_events(
                    raw_events,
                    args,
                    strategy_key=f"tqqq_cutoff_exit|{entry_case}|{spec.key()}|all_exit_adv={adverse:.2f}",
                    adverse_per_share=adverse,
                )
                metrics = summarize(trades, split_date, recent_start)
                row = {
                    "entry_case": entry_case,
                    "spec_key": spec.key(),
                    "target": spec.target,
                    "stop": spec.stop,
                    "max_hold": spec.max_hold,
                    "profit_age": spec.profit_age,
                    "profit_min_gross": spec.profit_min_gross,
                    "protect_trigger": spec.protect_trigger,
                    "protect_lock": spec.protect_lock,
                    "trail_distance": spec.trail_distance,
                    "adverse_per_share": adverse,
                    "entry_opportunities": len(entries),
                    **flatten_metrics(metrics),
                }
                row.update(goal_checks(row))
                row["selection_score"] = selection_score(row)
                rows.append(row)

    summary_path = args.out_dir / "cutoff_exit_optimization_summary.csv"
    rows.sort(key=sort_key, reverse=True)
    write_rows(summary_path, rows)

    selected = select_exports(rows)
    export_paths = export_selected_trades(args, sessions, entries_by_case, selected, adverse_values)
    report_path = args.out_dir / "cutoff_exit_optimization_report.md"
    write_report(report_path, args, rows, selected, export_paths, split_date, recent_start)
    summary = {
        "data": str(args.data),
        "touch_entries": str(args.touch_entries),
        "through_entries": str(args.through_entries),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "specs": len(specs),
        "tested_rows": len(rows),
        "summary_csv": str(summary_path),
        "report": str(report_path),
        "selected": selected,
        "export_paths": export_paths,
        "top_rows": rows[:12],
    }
    (args.out_dir / "cutoff_exit_optimization_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_exit_specs() -> list[ExitSpec]:
    targets = [0.80, 0.90, 1.00, 1.10, 1.20]
    stops = [0.25, 0.30, 0.35, 0.40]
    max_holds = [45, 55, 70]
    checkpoints = [
        (30, 0.15),
        (30, 0.20),
        (40, 0.20),
        (40, 0.30),
        (50, 0.30),
        (999, 999.0),
    ]
    protections = [(999.0, 0.0, 999.0)]
    protections.extend(
        (trigger, lock, 999.0)
        for trigger in [0.30, 0.40, 0.50]
        for lock in [0.10, 0.15, 0.20]
        if lock < trigger
    )
    protections.extend(
        (trigger, lock, trail)
        for trigger in [0.40, 0.50]
        for lock in [0.10, 0.15]
        for trail in [0.30, 0.40]
        if lock < trigger and trail < trigger
    )

    specs = {
        ExitSpec(
            target=target,
            stop=stop,
            max_hold=max_hold,
            profit_age=profit_age,
            profit_min_gross=profit_min,
            protect_trigger=trigger,
            protect_lock=lock,
            trail_distance=trail,
        )
        for target in targets
        for stop in stops
        for max_hold in max_holds
        for profit_age, profit_min in checkpoints
        for trigger, lock, trail in protections
    }
    specs.add(ExitSpec(1.00, 0.30, 70, 40, 0.20, 999.0, 0.0, 999.0))
    return sorted(specs, key=lambda spec: spec.key())


def read_entries(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(path)
    frame = frame.sort_values(["session_date", "entry_time"]).reset_index(drop=True)
    return frame.to_dict("records")


def simulate_raw_events(
    entries: list[dict[str, Any]],
    sessions: dict[str, Any],
    spec: ExitSpec,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for row in entries:
        session_date = str(row["session_date"])
        session = sessions[session_date]
        entry_index = int(row["entry_index"])
        entry = float(row["entry"])
        initial_stop = round_cent(entry - spec.stop)
        target = round_cent(entry + spec.target)
        max_exit_index = min(len(session) - 1, entry_index + spec.max_hold)
        exit_index = max_exit_index
        exit_price = float(session.close[max_exit_index])
        outcome = "time_exit"
        active_stop = initial_stop
        mfe = 0.0
        protection_active = False
        for index in range(entry_index, max_exit_index + 1):
            age = index - entry_index
            open_price = float(session.open[index])
            high = float(session.high[index])
            low = float(session.low[index])
            close = float(session.close[index])

            if index > entry_index and open_price <= active_stop:
                exit_index = index
                exit_price = open_price
                outcome = "stop_gap_open" if not protection_active else "protected_stop_gap_open"
                break

            stop_hit = low <= active_stop
            target_hit = high >= target
            if stop_hit and target_hit:
                exit_index = index
                exit_price = active_stop
                outcome = "ambiguous_stop" if not protection_active else "ambiguous_protected_stop"
                break
            if stop_hit:
                exit_index = index
                exit_price = active_stop
                if protection_active and spec.has_trail and active_stop > round_cent(entry + spec.protect_lock):
                    outcome = "trailing_stop"
                elif protection_active:
                    outcome = "protective_stop"
                else:
                    outcome = "stop"
                break
            if target_hit:
                exit_index = index
                exit_price = target
                outcome = "target"
                break

            mfe = max(mfe, high - entry)
            if spec.has_protection and mfe >= spec.protect_trigger:
                protection_active = True
                protected_stop = round_cent(entry + spec.protect_lock)
                if spec.has_trail:
                    protected_stop = max(protected_stop, round_cent(high - spec.trail_distance))
                active_stop = max(active_stop, protected_stop)

            if (
                spec.has_checkpoint
                and age >= spec.profit_age
                and close - entry >= spec.profit_min_gross
            ):
                exit_index = index
                exit_price = close
                outcome = "profit_checkpoint_exit"
                break

        event = dict(row)
        event.update(
            {
                "exit_index": exit_index,
                "exit_time": session.timestamp[exit_index],
                "exit": round(float(exit_price), 6),
                "stop": round(initial_stop, 6),
                "target": round(target, 6),
                "gross_per_share": round(float(exit_price) - entry, 6),
                "outcome": outcome,
                "hold_minutes": max(0, exit_index - entry_index),
                "mfe": round(mfe, 6),
                "exit_spec": spec.key(),
            }
        )
        events.append(event)
    return events


def price_events(
    events: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    strategy_key: str,
    adverse_per_share: float,
) -> list[dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    daily_net_by_date: dict[str, float] = defaultdict(float)
    commission_side = float(args.commission_per_share_side)
    commission_per_share = 2 * commission_side
    for row in events:
        session_date = str(row["session_date"])
        daily_net = daily_net_by_date[session_date]
        if daily_net <= -float(args.daily_loss_limit):
            continue
        entry = float(row["entry"])
        stop = float(row["stop"])
        stop_distance = max(0.0, entry - stop)
        remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net)
        max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
        max_capital_shares = math.floor(equity / max(entry + commission_side, 1e-9))
        shares = max(0, min(max_risk_shares, max_capital_shares))
        if shares <= 0:
            continue
        exit_price = float(row["exit"]) - adverse_per_share
        gross_per_share = exit_price - entry
        net_per_share = gross_per_share - commission_per_share
        net_pnl = net_per_share * shares
        trade = {
            "strategy_key": strategy_key,
            "session_date": session_date,
            "motif": row["motif"],
            "side": row["side"],
            "signal_index": int(row["signal_index"]),
            "signal_time": row["signal_time"],
            "signal_time_et": format_et(str(row["signal_time"])),
            "limit_price": round(float(row["limit_price"]), 6),
            "fill_mode": row["fill_mode"],
            "ttl_bars": int(row["ttl_bars"]),
            "fill_wait_minutes": int(row["fill_wait_minutes"]),
            "entry_index": int(row["entry_index"]),
            "exit_index": int(row["exit_index"]),
            "entry_time": row["entry_time"],
            "entry_time_et": format_et(str(row["entry_time"])),
            "exit_time": row["exit_time"],
            "exit_time_et": format_et(str(row["exit_time"])),
            "entry": round(entry, 6),
            "exit": round(exit_price, 6),
            "original_exit": round(float(row["exit"]), 6),
            "exit_adverse_per_share": round(adverse_per_share, 6),
            "stop": round(stop, 6),
            "target": round(float(row["target"]), 6),
            "gross_per_share": round(gross_per_share, 6),
            "commission_per_share": round(commission_per_share, 6),
            "net_per_share": round(net_per_share, 6),
            "shares": shares,
            "notional": round(entry * shares, 2),
            "equity_before": round(equity, 6),
            "equity_after": round(equity + net_pnl, 6),
            "net_pnl": round(net_pnl, 6),
            "outcome": row["outcome"],
            "hold_minutes": int(row["hold_minutes"]),
            "mfe": row.get("mfe", ""),
            "base_entry_index": int(row["base_entry_index"]),
            "anchor": row["anchor"],
            "original_entry": round(float(row["original_entry"]), 6),
            "original_net_pnl": round(float(row["original_net_pnl"]), 6),
            "original_outcome": row["original_outcome"],
        }
        trades.append(trade)
        equity = float(trade["equity_after"])
        daily_net_by_date[session_date] += float(trade["net_pnl"])
    return trades


def summarize(trades: list[dict[str, Any]], split_date: str, recent_start: date) -> dict[str, Any]:
    return {
        "all": summarize_subset(trades),
        "validation": summarize_subset([row for row in trades if str(row["session_date"]) >= split_date]),
        "recent": summarize_subset(
            [row for row in trades if date.fromisoformat(str(row["session_date"])) >= recent_start]
        ),
    }


def summarize_subset(trades: list[dict[str, Any]]) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "total_net_pnl": 0.0,
            "worst_day": 0.0,
            "time_exit_pct": 0.0,
            "profit_factor": 0.0,
            "avg_net_pnl": 0.0,
            "outcomes": {},
        }
    wins = [float(row["net_pnl"]) for row in trades if float(row["net_pnl"]) > 0]
    losses = [float(row["net_pnl"]) for row in trades if float(row["net_pnl"]) <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = -sum(losses) / len(losses) if losses else 0.0
    daily: dict[str, float] = defaultdict(float)
    outcomes = Counter(str(row["outcome"]) for row in trades)
    for row in trades:
        daily[str(row["session_date"])] += float(row["net_pnl"])
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "payoff_ratio": avg_win / avg_loss if avg_loss else (999999.0 if wins else 0.0),
        "total_net_pnl": sum(float(row["net_pnl"]) for row in trades),
        "worst_day": min([0.0, *daily.values()]) if daily else 0.0,
        "time_exit_pct": outcomes.get("time_exit", 0) / len(trades),
        "profit_factor": sum(wins) / (-sum(losses)) if losses else (999999.0 if wins else 0.0),
        "avg_net_pnl": sum(float(row["net_pnl"]) for row in trades) / len(trades),
        "outcomes": dict(outcomes),
    }


def flatten_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for scope, subset in metrics.items():
        for key, value in subset.items():
            if key == "outcomes":
                row[f"{scope}_outcomes"] = json.dumps(value, sort_keys=True)
            else:
                row[f"{scope}_{key}"] = value
    return row


def goal_checks(row: dict[str, Any]) -> dict[str, Any]:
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
    return {**checks, "goal_shape_pass": all(checks.values())}


def selection_score(row: dict[str, Any]) -> float:
    if not bool(row.get("goal_shape_pass", False)):
        return -1e9
    return (
        float(row.get("all_payoff_ratio", 0.0)) * 100000
        + float(row.get("all_total_net_pnl", 0.0)) / 10
        + float(row.get("validation_total_net_pnl", 0.0)) / 20
        + float(row.get("recent_total_net_pnl", 0.0)) / 10
    )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["entry_case"],
        bool(row.get("goal_shape_pass", False)),
        float(row.get("selection_score", -1e9)),
        float(row.get("all_payoff_ratio", 0.0)),
        float(row.get("all_total_net_pnl", 0.0)),
    )


def select_exports(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for entry_case in sorted({str(row["entry_case"]) for row in rows}):
        stress_rows = [
            row
            for row in rows
            if str(row["entry_case"]) == entry_case
            and abs(float(row["adverse_per_share"]) - 0.03) < 1e-9
            and bool(row.get("goal_shape_pass", False))
        ]
        stress_rows.sort(
            key=lambda row: (
                float(row.get("selection_score", -1e9)),
                float(row.get("all_payoff_ratio", 0.0)),
                float(row.get("all_total_net_pnl", 0.0)),
            ),
            reverse=True,
        )
        if stress_rows:
            selected.append(stress_rows[0])
    return selected


def export_selected_trades(
    args: argparse.Namespace,
    sessions: dict[str, Any],
    entries_by_case: dict[str, list[dict[str, Any]]],
    selected: list[dict[str, Any]],
    adverse_values: list[float],
) -> dict[str, str]:
    paths: dict[str, str] = {}
    for row in selected:
        entry_case = str(row["entry_case"])
        spec = spec_from_row(row)
        entries = entries_by_case[entry_case]
        raw_events = simulate_raw_events(entries, sessions, spec)
        for adverse in sorted(set([0.0, 0.03, *adverse_values])):
            trades = price_events(
                raw_events,
                args,
                strategy_key=f"tqqq_cutoff_exit|{entry_case}|{spec.key()}|all_exit_adv={adverse:.2f}",
                adverse_per_share=adverse,
            )
            stem = safe_file_stem(f"{entry_case}|{spec.key()}|adv{adverse:.2f}")
            path = args.out_dir / f"{stem}_trades.csv"
            write_rows(path, trades)
            paths[f"{entry_case}|adv{adverse:.2f}"] = str(path)
    return paths


def spec_from_row(row: dict[str, Any]) -> ExitSpec:
    return ExitSpec(
        target=float(row["target"]),
        stop=float(row["stop"]),
        max_hold=int(row["max_hold"]),
        profit_age=int(row["profit_age"]),
        profit_min_gross=float(row["profit_min_gross"]),
        protect_trigger=float(row["protect_trigger"]),
        protect_lock=float(row["protect_lock"]),
        trail_distance=float(row["trail_distance"]),
    )


def write_report(
    path: Path,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    export_paths: dict[str, str],
    split_date: str,
    recent_start: date,
) -> None:
    stress_rows = [row for row in rows if abs(float(row["adverse_per_share"]) - 0.03) < 1e-9]
    stress_rows.sort(
        key=lambda row: (
            row["entry_case"],
            bool(row.get("goal_shape_pass", False)),
            float(row.get("selection_score", -1e9)),
        ),
        reverse=True,
    )
    baseline_rows = [
        row
        for row in rows
        if row["spec_key"] == ExitSpec(1.00, 0.30, 70, 40, 0.20, 999.0, 0.0, 999.0).key()
    ]
    baseline_rows.sort(key=lambda row: (row["entry_case"], float(row["adverse_per_share"])))
    lines = [
        "# TQQQ 15:15 Cutoff Exit Layer Optimization",
        "",
        f"- touch entries: `{args.touch_entries}`",
        f"- through entries: `{args.through_entries}`",
        f"- split date: {split_date}",
        f"- recent start: {recent_start.isoformat()}",
        "- entry path is fixed: limit at signal close, 3m TTL, no signals after 15:15 ET",
        "- stress rows mark every exit worse by the listed dollars/share",
        "",
        "## Baseline",
        "",
        "| entry case | adverse | trades | win | payoff | all net | validation net | recent trades | recent win | recent net | time_exit | pass |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in baseline_rows:
        lines.append(metrics_row(row))
    lines.extend(
        [
            "",
            "## Selected 3c-Stress Candidates",
            "",
            "| entry case | spec | trades | win | payoff | all net | validation net | recent trades | recent win | recent net | time_exit |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in selected:
        lines.append(
            "| "
            f"{row['entry_case']} | "
            f"`{row['spec_key']}` | "
            f"{int(row['all_trades'])} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"{float(row['all_payoff_ratio']):.2f} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{int(row['recent_trades'])} | "
            f"{float(row['recent_win_rate']):.1%} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"{float(row['all_time_exit_pct']):.1%} |"
        )
    lines.extend(
        [
            "",
            "## Top 3c-Stress Rows",
            "",
            "| entry case | spec | win | payoff | all net | validation net | recent win | recent net | pass |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in stress_rows[:20]:
        lines.append(
            "| "
            f"{row['entry_case']} | "
            f"`{row['spec_key']}` | "
            f"{float(row['all_win_rate']):.1%} | "
            f"{float(row['all_payoff_ratio']):.2f} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{float(row['recent_win_rate']):.1%} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"{'pass' if row['goal_shape_pass'] else 'fail'} |"
        )
    lines.extend(["", "## Exported Trade Files", ""])
    for key, value in sorted(export_paths.items()):
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Break-even/trailing protection is only allowed after favorable excursion, so it is a path-dependent execution rule rather than a signal re-selection.",
            "- Stop-first handling remains conservative for bars that touch stop and target together.",
            "- The optimization target is 3c all-exit stress; no-stress exports are provided for review, but are not the acceptance benchmark.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def metrics_row(row: dict[str, Any]) -> str:
    return (
        "| "
        f"{row['entry_case']} | "
        f"${float(row['adverse_per_share']):.2f} | "
        f"{int(row['all_trades'])} | "
        f"{float(row['all_win_rate']):.1%} | "
        f"{float(row['all_payoff_ratio']):.2f} | "
        f"${float(row['all_total_net_pnl']):,.2f} | "
        f"${float(row['validation_total_net_pnl']):,.2f} | "
        f"{int(row['recent_trades'])} | "
        f"{float(row['recent_win_rate']):.1%} | "
        f"${float(row['recent_total_net_pnl']):,.2f} | "
        f"{float(row['all_time_exit_pct']):.1%} | "
        f"{'pass' if row['goal_shape_pass'] else 'fail'} |"
    )


def round_cent(value: float) -> float:
    return round(value + 1e-9, 2)


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def format_et(timestamp: str) -> str:
    parsed = pd.Timestamp(timestamp)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    return parsed.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M")


def safe_file_stem(value: str) -> str:
    return (
        value.replace("|", "_")
        .replace(".", "p")
        .replace("-", "m")
        .replace("/", "_")
        .replace(":", "")
    )


if __name__ == "__main__":
    raise SystemExit(main())
