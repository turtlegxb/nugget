from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import sys
from collections import defaultdict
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
from mine_tqqq_scalps import (  # noqa: E402
    Trade,
    group_signals,
    round_cent,
    summarize,
    to_native,
    validation_split_date,
    write_trades,
)
from mine_tqqq_tree_scalps import backtest_tree_candidate  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_IN_DIR = ROOT_DIR / "data/research/tqqq_quota_regime_ml_single"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_quota_regime_ml_optimization"

RECOMMENDED_SELECTION = "top2_floor0.00"
RECOMMENDED_GATE_FEATURE = "qqq_ret_std_30"
RECOMMENDED_GATE_THRESHOLD = 0.000597151


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze TQQQ quota-regime ML optimization diagnostics.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--selection", default=RECOMMENDED_SELECTION)
    parser.add_argument("--gate-feature", default=RECOMMENDED_GATE_FEATURE)
    parser.add_argument("--gate-threshold", type=float, default=RECOMMENDED_GATE_THRESHOLD)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--target-per-share", type=float, default=1.50)
    parser.add_argument("--stop-per-share", type=float, default=0.80)
    parser.add_argument("--max-hold-minutes", type=int, default=55)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(args.in_dir / "candidates.csv")
    selected = pd.read_csv(args.in_dir / "selected_signals.csv")
    sessions = load_rth_sessions(args.data)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)

    sensitivity = build_gate_sensitivity(candidates, args)
    sensitivity_path = args.out_dir / "gate_sensitivity.csv"
    sensitivity.to_csv(sensitivity_path, index=False)
    sensitivity_svg = args.out_dir / "gate_sensitivity_heatmap.svg"
    sensitivity_svg.write_text(render_gate_heatmap(sensitivity), encoding="utf-8")

    selected_base = selected[selected["selection"].eq(args.selection)].copy()
    gated_signals = selected_base[selected_base[args.gate_feature] <= args.gate_threshold].copy()
    blocked_signals = selected_base[selected_base[args.gate_feature] > args.gate_threshold].copy()

    stress = build_execution_stress(gated_signals, sessions, split_date, recent_start, args)
    stress_path = args.out_dir / "execution_stress.csv"
    stress.to_csv(stress_path, index=False)
    stress_report = args.out_dir / "execution_stress_report.md"
    stress_report.write_text(render_stress_report(stress, args), encoding="utf-8")
    stress_svg = args.out_dir / "execution_stress_heatmap.svg"
    stress_svg.write_text(render_stress_heatmap(stress), encoding="utf-8")

    blocked_trades = backtest_blocked_signals(blocked_signals, sessions, args)
    blocked_trades_path = args.out_dir / "filtered_out_trades.csv"
    write_trades(blocked_trades_path, blocked_trades)
    blocked_recent_trades = [trade for trade in blocked_trades if date.fromisoformat(trade.session_date) >= recent_start]
    blocked_recent_path = args.out_dir / "filtered_out_recent_30d_trades.csv"
    write_trades(blocked_recent_path, blocked_recent_trades)

    summary = {
        "data": str(args.data),
        "input_dir": str(args.in_dir),
        "output_dir": str(args.out_dir),
        "selection": args.selection,
        "gate": f"{args.gate_feature} <= {args.gate_threshold}",
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "gated_signal_count": int(len(gated_signals)),
        "blocked_signal_count": int(len(blocked_signals)),
        "filtered_out_trades": len(blocked_trades),
        "filtered_out_recent_30d_trades": len(blocked_recent_trades),
        "outputs": {
            "gate_sensitivity_csv": str(sensitivity_path),
            "gate_sensitivity_heatmap": str(sensitivity_svg),
            "execution_stress_csv": str(stress_path),
            "execution_stress_report": str(stress_report),
            "execution_stress_heatmap": str(stress_svg),
            "filtered_out_trades": str(blocked_trades_path),
            "filtered_out_recent_30d_trades": str(blocked_recent_path),
            "summary": str(args.out_dir / "summary.json"),
        },
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_gate_sensitivity(candidates: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    pattern = re.compile(rf"{re.escape(args.gate_feature)}_le_([0-9.eE+-]+)_q([0-9.]+)")
    for row in candidates.itertuples(index=False):
        gate_spec = str(row.gate_spec)
        match = pattern.fullmatch(gate_spec)
        if not match:
            continue
        rows.append(
            {
                "selection": f"top{int(row.quota_per_day)}_floor{float(row.score_floor):.2f}",
                "quota_per_day": int(row.quota_per_day),
                "score_floor": float(row.score_floor),
                "gate_threshold": float(match.group(1)),
                "gate_quantile": float(match.group(2)),
                "all_trades": int(row.all_trades),
                "all_win_rate": float(row.all_win_rate),
                "all_payoff_ratio": float(row.all_payoff_ratio),
                "all_total_net_pnl": float(row.all_total_net_pnl),
                "all_worst_day": float(row.all_worst_day),
                "validation_trades": int(row.validation_trades),
                "validation_win_rate": float(row.validation_win_rate),
                "validation_payoff_ratio": float(row.validation_payoff_ratio),
                "validation_total_net_pnl": float(row.validation_total_net_pnl),
                "recent_trades": int(row.recent_trades),
                "recent_win_rate": float(row.recent_win_rate),
                "recent_total_net_pnl": float(row.recent_total_net_pnl),
                "formal_pass": bool(row.formal_pass),
                "hard_pass": bool(row.hard_pass),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["selection", "gate_quantile"]).reset_index(drop=True)
    return out


def build_execution_stress(
    signals: pd.DataFrame,
    sessions: dict[str, Any],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for slippage in (0.0, 0.01, 0.02, 0.03, 0.05):
        for entry_delay in (0, 1, 2):
            for exit_delay in (0, 1):
                trades = backtest_with_execution_costs(
                    signals,
                    sessions,
                    args,
                    slippage_per_share_side=slippage,
                    entry_delay_minutes=entry_delay,
                    exit_delay_minutes=exit_delay,
                )
                all_metrics = summarize(trades)
                validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
                recent_metrics = summarize(
                    [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
                )
                rows.append(
                    {
                        "slippage_per_share_side": slippage,
                        "entry_delay_minutes": entry_delay,
                        "exit_delay_minutes": exit_delay,
                        **prefix("all", all_metrics),
                        **prefix("validation", validation_metrics),
                        **prefix("recent", recent_metrics),
                        "hard_pass": hard_pass(all_metrics),
                        "validation_shape": validation_metrics["trades"] >= 60
                        and validation_metrics["win_rate"] > 0.60
                        and validation_metrics["payoff_ratio"] > 1.0
                        and validation_metrics["total_net_pnl"] > 0,
                    }
                )
    return pd.DataFrame(rows)


def backtest_with_execution_costs(
    signals: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
    *,
    slippage_per_share_side: float,
    entry_delay_minutes: int,
    exit_delay_minutes: int,
) -> list[Trade]:
    trades: list[Trade] = []
    grouped = group_signals(signals.sort_values(["session_date", "entry_index"]))
    equity = float(args.initial_capital)
    for session_date in sorted(grouped):
        session = sessions[session_date]
        last_exit_index = -1
        daily_net = 0.0
        daily_count = 0
        for signal in grouped[session_date]:
            raw_entry_index = int(signal["entry_index"])
            entry_index = raw_entry_index + entry_delay_minutes
            if entry_index >= len(session) or entry_index <= last_exit_index:
                continue
            if daily_net <= -float(args.daily_loss_limit):
                break
            if daily_count >= int(args.max_trades_per_day):
                break
            trade = simulate_trade_with_execution_costs(
                session,
                session_date,
                signal,
                args,
                equity_before=equity,
                daily_net=daily_net,
                entry_index=entry_index,
                slippage_per_share_side=slippage_per_share_side,
                entry_delay_minutes=entry_delay_minutes,
                exit_delay_minutes=exit_delay_minutes,
            )
            if trade is None:
                continue
            trades.append(trade)
            equity = trade.equity_after
            daily_net += trade.net_pnl
            last_exit_index = trade.exit_index
            daily_count += 1
    return trades


def simulate_trade_with_execution_costs(
    session: Any,
    session_date: str,
    signal: dict[str, Any],
    args: argparse.Namespace,
    *,
    equity_before: float,
    daily_net: float,
    entry_index: int,
    slippage_per_share_side: float,
    entry_delay_minutes: int,
    exit_delay_minutes: int,
) -> Trade | None:
    side = str(signal["side"])
    commission_per_share = 2.0 * float(args.commission_per_share_side)
    remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net)
    max_stop_loss_per_share = float(args.stop_per_share) + commission_per_share + 2.0 * slippage_per_share_side
    entry_raw = float(session.open[entry_index])
    entry = entry_raw + slippage_per_share_side if side == "long" else entry_raw - slippage_per_share_side
    max_capital_shares = math.floor(equity_before / max(entry + float(args.commission_per_share_side), 1e-9))
    max_risk_shares = math.floor(remaining_daily_loss / max(max_stop_loss_per_share, 1e-9))
    shares = max(0, min(max_capital_shares, max_risk_shares))
    if shares <= 0:
        return None
    if side == "long":
        target = round_cent(entry + float(args.target_per_share))
        stop = round_cent(entry - float(args.stop_per_share))
    else:
        target = round_cent(entry - float(args.target_per_share))
        stop = round_cent(entry + float(args.stop_per_share))
    max_exit_index = min(len(session) - 1, entry_index + int(args.max_hold_minutes))
    trigger_index = max_exit_index
    trigger_price = float(session.close[max_exit_index])
    outcome = "time_exit"
    for index in range(entry_index, max_exit_index + 1):
        open_price = float(session.open[index])
        if index > entry_index:
            if side == "long" and open_price <= stop:
                trigger_index = index
                trigger_price = open_price
                outcome = "stop_gap_open"
                break
            if side == "short" and open_price >= stop:
                trigger_index = index
                trigger_price = open_price
                outcome = "stop_gap_open"
                break
        if side == "long":
            stop_hit = float(session.low[index]) <= stop
            target_hit = float(session.high[index]) >= target
        else:
            stop_hit = float(session.high[index]) >= stop
            target_hit = float(session.low[index]) <= target
        if stop_hit and target_hit:
            trigger_index = index
            trigger_price = stop
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            trigger_index = index
            trigger_price = stop
            outcome = "stop"
            break
        if target_hit:
            trigger_index = index
            trigger_price = target
            outcome = "target"
            break
    exit_index = min(len(session) - 1, trigger_index + exit_delay_minutes)
    if exit_delay_minutes > 0:
        exit_raw = float(session.open[exit_index])
    else:
        exit_raw = trigger_price
    exit_price = exit_raw - slippage_per_share_side if side == "long" else exit_raw + slippage_per_share_side
    gross_per_share = exit_price - entry if side == "long" else entry - exit_price
    net_per_share = gross_per_share - commission_per_share
    net_pnl = net_per_share * shares
    equity_after = equity_before + net_pnl
    return Trade(
        strategy_key=(
            f"quota_regime_ml|exec_stress|slip={slippage_per_share_side:.2f}|"
            f"entry_delay={entry_delay_minutes}|exit_delay={exit_delay_minutes}"
        ),
        session_date=session_date,
        motif="quota_regime_ml",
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
        outcome=outcome if exit_delay_minutes == 0 else f"{outcome}_delayed_exit",
        hold_minutes=max(0, exit_index - entry_index),
    )


def backtest_blocked_signals(
    blocked: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> list[Trade]:
    frame = blocked.sort_values(["session_date", "entry_index"]).copy()
    frame["motif"] = "quota_regime_filtered_out"
    frame["variant"] = "hgb_top_per_day_rejected_by_gate"
    grouped = group_signals(frame)
    candidate = {
        "motif": "quota_regime_filtered_out",
        "side": "long",
        "variant": "hgb_top_per_day_rejected_by_gate",
        "filter_spec": f"{args.selection}|{args.gate_feature}>{args.gate_threshold:.9f}",
        "signal_count": len(frame),
        "target_per_share": float(args.target_per_share),
        "stop_per_share": float(args.stop_per_share),
        "max_hold_minutes": int(args.max_hold_minutes),
        "initial_capital": float(args.initial_capital),
        "commission_per_share_side": float(args.commission_per_share_side),
        "round_trip_commission_per_share": 2 * float(args.commission_per_share_side),
        "daily_loss_limit": float(args.daily_loss_limit),
        "max_trades_per_day": int(args.max_trades_per_day),
    }
    strategy_key = (
        f"quota_regime_filtered_out|long|top2_floor0.00|"
        f"{args.gate_feature}>{args.gate_threshold:.9f}|t={args.target_per_share:.2f}|"
        f"s={args.stop_per_share:.2f}|h={args.max_hold_minutes}"
    )
    return backtest_tree_candidate(grouped, sessions, candidate, strategy_key=strategy_key)


def prefix(name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{name}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def hard_pass(metrics: dict[str, Any]) -> bool:
    return (
        metrics["trades"] > 200
        and metrics["win_rate"] > 0.60
        and metrics["payoff_ratio"] > 1.0
        and metrics["worst_day"] >= -500.0 - 1e-6
    )


def render_gate_heatmap(frame: pd.DataFrame) -> str:
    if frame.empty:
        return empty_svg("No gate sensitivity rows")
    selections = list(dict.fromkeys(frame["selection"]))
    quantiles = sorted(frame["gate_quantile"].unique())
    cell_w = 104
    cell_h = 54
    left = 150
    top = 92
    width = left + cell_w * len(quantiles) + 36
    height = top + cell_h * len(selections) + 78
    vals = frame["validation_total_net_pnl"].astype(float)
    vmin, vmax = vals.min(), vals.max()

    def color(value: float) -> str:
        if vmax <= vmin:
            ratio = 0.5
        else:
            ratio = (value - vmin) / (vmax - vmin)
        red = int(220 - 140 * ratio)
        green = int(90 + 90 * ratio)
        blue = int(90 + 20 * ratio)
        return f"rgb({red},{green},{blue})"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="TQQQ gate sensitivity heatmap">',
        "<style>text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;fill:#172033}.title{font-size:22px;font-weight:700}.sub{font-size:12px;fill:#526071}.axis{font-size:11px;fill:#526071}.cell{font-size:10px;fill:#fff;font-weight:600}</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        '<text class="title" x="28" y="36">TQQQ Gate Sensitivity: QQQ 30m Realized Vol Threshold</text>',
        '<text class="sub" x="28" y="60">Cell color = validation net PnL. Text = all win / payoff / trades. Border = formal pass.</text>',
    ]
    for i, q in enumerate(quantiles):
        x = left + i * cell_w + cell_w / 2
        parts.append(f'<text class="axis" x="{x:.1f}" y="{top - 20}" text-anchor="middle">q{q:.2f}</text>')
    lookup = {(row.selection, row.gate_quantile): row for row in frame.itertuples(index=False)}
    for y_index, selection in enumerate(selections):
        y = top + y_index * cell_h
        parts.append(f'<text class="axis" x="{left - 12}" y="{y + 29}" text-anchor="end">{html.escape(selection)}</text>')
        for x_index, q in enumerate(quantiles):
            row = lookup.get((selection, q))
            x = left + x_index * cell_w
            if row is None:
                parts.append(f'<rect x="{x}" y="{y}" width="{cell_w - 5}" height="{cell_h - 5}" fill="#f1f5f9"/>')
                continue
            stroke = "#111827" if bool(row.formal_pass) else "#e5e7eb"
            stroke_w = 2 if bool(row.formal_pass) else 1
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w - 5}" height="{cell_h - 5}" fill="{color(float(row.validation_total_net_pnl))}" stroke="{stroke}" stroke-width="{stroke_w}" rx="4"/>'
            )
            parts.append(
                f'<text class="cell" x="{x + (cell_w - 5) / 2:.1f}" y="{y + 18}" text-anchor="middle">{float(row.all_win_rate):.1%}</text>'
            )
            parts.append(
                f'<text class="cell" x="{x + (cell_w - 5) / 2:.1f}" y="{y + 32}" text-anchor="middle">PR {float(row.all_payoff_ratio):.2f}</text>'
            )
            parts.append(
                f'<text class="cell" x="{x + (cell_w - 5) / 2:.1f}" y="{y + 46}" text-anchor="middle">{int(row.all_trades)}x</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def render_stress_report(stress: pd.DataFrame, args: argparse.Namespace) -> str:
    hard_count = int(stress["hard_pass"].sum())
    validation_count = int((stress["hard_pass"] & stress["validation_shape"]).sum())
    top = stress.sort_values(
        ["hard_pass", "validation_shape", "slippage_per_share_side", "entry_delay_minutes", "exit_delay_minutes"],
        ascending=[False, False, True, True, True],
    ).head(12)
    lines = [
        "# TQQQ Execution Stress",
        "",
        "## Setup",
        "",
        f"- selection: `{RECOMMENDED_SELECTION}`",
        f"- gate: `{args.gate_feature} <= {args.gate_threshold}`",
        f"- base commission: `${args.commission_per_share_side:.2f}/share/side`",
        "- stress dimensions: per-side slippage, entry delay, exit delay",
        "",
        "## Result",
        "",
        f"- hard-pass scenarios: {hard_count}/{len(stress)}",
        f"- hard-pass plus validation-shape scenarios: {validation_count}/{len(stress)}",
        "",
        "| slip/side | entry delay | exit delay | trades | win | payoff | net | worst day | valid win | valid payoff |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in top.itertuples(index=False):
        lines.append(
            f"| ${row.slippage_per_share_side:.2f} | {row.entry_delay_minutes}m | {row.exit_delay_minutes}m | "
            f"{row.all_trades} | {row.all_win_rate:.2%} | {row.all_payoff_ratio:.3f} | "
            f"${row.all_total_net_pnl:,.0f} | ${row.all_worst_day:,.0f} | "
            f"{row.validation_win_rate:.2%} | {row.validation_payoff_ratio:.3f} |"
        )
    return "\n".join(lines) + "\n"


def render_stress_heatmap(stress: pd.DataFrame) -> str:
    base = stress[stress["exit_delay_minutes"].eq(0)].copy()
    if base.empty:
        return empty_svg("No stress rows")
    delays = sorted(base["entry_delay_minutes"].unique())
    slips = sorted(base["slippage_per_share_side"].unique())
    cell_w = 130
    cell_h = 62
    left = 120
    top = 88
    width = left + cell_w * len(slips) + 40
    height = top + cell_h * len(delays) + 70
    vals = base["all_total_net_pnl"].astype(float)
    vmin, vmax = vals.min(), vals.max()

    def color(value: float) -> str:
        ratio = 0.5 if vmax <= vmin else (value - vmin) / (vmax - vmin)
        red = int(180 - 90 * ratio)
        green = int(80 + 120 * ratio)
        blue = int(90 + 20 * ratio)
        return f"rgb({red},{green},{blue})"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="TQQQ execution stress heatmap">',
        "<style>text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;fill:#172033}.title{font-size:22px;font-weight:700}.sub{font-size:12px;fill:#526071}.axis{font-size:11px;fill:#526071}.cell{font-size:10px;fill:#fff;font-weight:600}</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        '<text class="title" x="28" y="36">TQQQ Execution Stress: exit delay 0m</text>',
        '<text class="sub" x="28" y="60">Cell color = all-sample net PnL. Border = hard pass.</text>',
    ]
    for i, slip in enumerate(slips):
        x = left + i * cell_w + cell_w / 2
        parts.append(f'<text class="axis" x="{x:.1f}" y="{top - 18}" text-anchor="middle">${slip:.2f}/side</text>')
    lookup = {(row.entry_delay_minutes, row.slippage_per_share_side): row for row in base.itertuples(index=False)}
    for y_index, delay in enumerate(delays):
        y = top + y_index * cell_h
        parts.append(f'<text class="axis" x="{left - 12}" y="{y + 34}" text-anchor="end">entry +{delay}m</text>')
        for x_index, slip in enumerate(slips):
            row = lookup[(delay, slip)]
            x = left + x_index * cell_w
            stroke = "#111827" if bool(row.hard_pass) else "#e5e7eb"
            stroke_w = 2 if bool(row.hard_pass) else 1
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w - 6}" height="{cell_h - 6}" fill="{color(float(row.all_total_net_pnl))}" stroke="{stroke}" stroke-width="{stroke_w}" rx="4"/>'
            )
            parts.append(f'<text class="cell" x="{x + 62:.1f}" y="{y + 20}" text-anchor="middle">{row.all_win_rate:.1%}</text>')
            parts.append(f'<text class="cell" x="{x + 62:.1f}" y="{y + 36}" text-anchor="middle">PR {row.all_payoff_ratio:.2f}</text>')
            parts.append(f'<text class="cell" x="{x + 62:.1f}" y="{y + 52}" text-anchor="middle">${row.all_total_net_pnl:,.0f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def empty_svg(text: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="220" viewBox="0 0 760 220">'
        '<rect width="100%" height="100%" fill="#fff"/>'
        f'<text x="30" y="55" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif" font-size="18">{html.escape(text)}</text>'
        "</svg>"
    )


if __name__ == "__main__":
    raise SystemExit(main())
