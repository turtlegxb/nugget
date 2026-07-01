from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_extended_activation_filters import build_fast_context_flags  # noqa: E402
from scan_tqqq_rolling_activation_monitor import (  # noqa: E402
    MonitorSpec,
    enrich_monitor_trade,
    load_orders,
    monitor_decision,
    timestamp_value,
)
from scan_tqqq_deployment_regime_gates import build_regime_features  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import FillScenario, replay_orders, safe_name, simulate_order  # noqa: E402
from validate_tqqq_monitor_deployment_start import summarize_rows_rebased  # noqa: E402


DEFAULT_DATA_DIR = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
DEFAULT_DATA = DEFAULT_DATA_DIR / "tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_QQQ_DATA = DEFAULT_DATA_DIR / "qqq_1m_730d_polygon_refresh.csv"
DEFAULT_SPY_DATA = DEFAULT_DATA_DIR / "spy_1m_730d_polygon_refresh.csv"
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_CANDIDATE_DIR = (
    ROOT_DIR
    / "data/research/tqqq_extended_activation_filter_selected_candidates_polygon_refresh_20260627_v1"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_live_paper_decision_ledger_20260627_v1"


@dataclass(frozen=True)
class BranchSpec:
    label: str
    target: float
    stop: float
    max_hold: int
    gate_feature: str = "none"
    gate_direction: str = "none"
    gate_quantile: float | None = None

    @property
    def gate_name(self) -> str:
        if self.gate_feature == "none":
            return "no_extra_regime_gate"
        return f"{self.gate_feature}_{self.gate_direction}_pastq{self.gate_quantile:.2f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build live-paper decision ledgers for current TQQQ deployment monitor branches."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qqq-data", type=Path, default=DEFAULT_QQQ_DATA)
    parser.add_argument("--spy-data", type=Path, default=DEFAULT_SPY_DATA)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--label", default="priorafter_lowtime_q20")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--deploy-date", default="")
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--criterion", default="sum_gt_0")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--entry-participation-pct", type=float, default=100.0)
    parser.add_argument("--min-fill-fraction", type=float, default=1.0)
    parser.add_argument("--exit-adverse-cents", type=float, default=3.0)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    deploy_date = args.deploy_date or split_date
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_orders = load_orders(args.candidate_dir / f"{args.label}_orders.csv")
    scenario = FillScenario(
        fill_through_cents=float(args.fill_through_cents),
        entry_participation_pct=float(args.entry_participation_pct),
        min_fill_fraction=float(args.min_fill_fraction),
        exit_adverse_cents=float(args.exit_adverse_cents),
    )
    monitor_spec = MonitorSpec(
        window=int(args.window),
        min_history=int(args.window),
        criterion=str(args.criterion),
        warmup_action="block",
    )
    branches = [
        BranchSpec("conservative_baseline_045_060_20", 0.45, 0.60, 20),
        BranchSpec("exit_challenger_040_080_15", 0.40, 0.80, 15),
        BranchSpec("regime_challenger_qpos_low_q80", 0.45, 0.60, 20, "qqq_prior_rth_close_pos", "low", 0.80),
        BranchSpec(
            "extended_gate_challenger_qqq_priorafter_runup_q35",
            0.45,
            0.60,
            20,
            "qqq_path_prior_after_max_runup_pct",
            "high",
            0.35,
        ),
    ]

    gate_flags = build_gate_flags(args, session_dates, branches)
    summary_rows: list[dict[str, Any]] = []
    outputs: dict[str, dict[str, str]] = {}
    for branch in branches:
        ledger, trades, branch_summary = build_branch_ledger(
            branch=branch,
            base_orders=base_orders,
            sessions=sessions,
            args=args,
            scenario=scenario,
            monitor_spec=monitor_spec,
            deploy_date=deploy_date,
            recent_start=recent_start,
            gate_pass_by_date=gate_flags[branch.gate_name],
        )
        branch_dir_prefix = safe_name(branch.label)
        ledger_path = args.out_dir / f"{branch_dir_prefix}_decision_ledger.csv"
        trades_path = args.out_dir / f"{branch_dir_prefix}_filled_trades.csv"
        write_rows(ledger_path, ledger)
        write_rows(trades_path, trades)
        summary_rows.append(branch_summary)
        outputs[branch.label] = {"decision_ledger": str(ledger_path), "filled_trades": str(trades_path)}

    summary_csv = args.out_dir / "live_paper_decision_ledger_summary.csv"
    summary_json = args.out_dir / "live_paper_decision_ledger_summary.json"
    report_path = args.out_dir / "live_paper_decision_ledger_report.md"
    write_rows(summary_csv, summary_rows)
    summary = {
        "data": str(args.data),
        "candidate_dir": str(args.candidate_dir),
        "label": args.label,
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "deploy_date": deploy_date,
        "recent_start": recent_start.isoformat(),
        "scenario": {
            "fill_through_cents": scenario.fill_through_cents,
            "entry_participation_pct": scenario.entry_participation_pct,
            "min_fill_fraction": scenario.min_fill_fraction,
            "exit_adverse_cents": scenario.exit_adverse_cents,
        },
        "monitor": {
            "window": monitor_spec.window,
            "criterion": monitor_spec.criterion,
            "warmup_action": monitor_spec.warmup_action,
        },
        "branches": summary_rows,
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
            "branches": outputs,
        },
        "audit": {
            "ledger_records_gate_monitor_overlap_daily_stop_and_fill_status": True,
            "deployment_equity_resets_to_initial_capital": True,
            "monitor_prefill_uses_only_pre_deploy_shadow_trades": True,
            "current_signal_uses_only_shadow_trades_exited_before_signal": True,
            "regime_thresholds_use_prior_sessions_only": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_gate_flags(
    args: argparse.Namespace,
    session_dates: list[str],
    branches: list[BranchSpec],
) -> dict[str, dict[str, bool]]:
    flags = {"no_extra_regime_gate": {session_date: True for session_date in session_dates}}
    needed = [branch for branch in branches if branch.gate_feature != "none"]
    if not needed:
        return flags
    features = build_regime_features(args, session_dates)
    specs = [
        {
            "name": branch.gate_name,
            "feature": branch.gate_feature,
            "direction": branch.gate_direction,
            "quantile": float(branch.gate_quantile),
        }
        for branch in needed
    ]
    computed, _audit = build_fast_context_flags(
        features,
        specs,
        session_dates,
        min_history=int(args.context_min_history),
        window=int(args.context_window),
    )
    flags.update(computed)
    return flags


def build_branch_ledger(
    *,
    branch: BranchSpec,
    base_orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
    scenario: FillScenario,
    monitor_spec: MonitorSpec,
    deploy_date: str,
    recent_start: date,
    gate_pass_by_date: dict[str, bool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    orders = base_orders.copy()
    orders["wf_target_per_share"] = branch.target
    orders["wf_stop_per_share"] = branch.stop
    orders["wf_max_hold_minutes"] = branch.max_hold
    orders["gate_pass"] = orders["session_date"].map(gate_pass_by_date).fillna(False).astype(bool)
    shadow_orders = orders[orders["gate_pass"]].copy()
    shadow_trades, shadow_audit = replay_orders(shadow_orders, sessions, args, scenario)
    shadow_trades = [
        enrich_monitor_trade({**trade, "strategy_key": f"{branch.label}|shadow|{scenario.key}"})
        for trade in shadow_trades
    ]
    shadow_sorted = sorted(shadow_trades, key=lambda row: timestamp_value(row.get("exit_time", "")))
    eligible_shadow: list[dict[str, Any]] = []
    shadow_index = 0
    while shadow_index < len(shadow_sorted) and str(shadow_sorted[shadow_index].get("session_date", "")) < deploy_date:
        eligible_shadow.append(shadow_sorted[shadow_index])
        shadow_index += 1

    ledger: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    deploy_orders = orders[orders["session_date"] >= deploy_date].copy()
    for session_date, group in deploy_orders.groupby("session_date", sort=True):
        if session_date not in sessions:
            continue
        session = sessions[session_date]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        for order in group.to_dict("records"):
            signal_time = timestamp_value(order.get("signal_time", ""))
            while shadow_index < len(shadow_sorted) and timestamp_value(shadow_sorted[shadow_index].get("exit_time", "")) < signal_time:
                eligible_shadow.append(shadow_sorted[shadow_index])
                shadow_index += 1

            base_row = ledger_base_row(branch, order, equity, daily_net, eligible_shadow)
            if daily_count >= int(args.max_trades_per_day) or daily_net <= -float(args.daily_loss_limit):
                ledger.append({**base_row, "decision_status": "daily_stop_blocked"})
                continue
            if not bool(order.get("gate_pass", False)):
                ledger.append({**base_row, "decision_status": "gate_blocked"})
                continue
            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                ledger.append({**base_row, "decision_status": "overlap_blocked"})
                continue

            decision = monitor_decision(eligible_shadow, monitor_spec)
            monitor_fields = decision_fields(decision)
            if not decision["allowed"]:
                ledger.append({**base_row, **monitor_fields, "decision_status": "monitor_blocked"})
                continue

            result = simulate_order(session, order, args, scenario, equity, daily_net, rng=None)
            if result["status"] != "filled":
                ledger.append(
                    {
                        **base_row,
                        **monitor_fields,
                        "decision_status": result["status"],
                        "desired_shares": result.get("desired_shares", ""),
                        "filled_shares": result.get("filled_shares", ""),
                        "fill_bar_volume": result.get("fill_bar_volume", ""),
                    }
                )
                continue

            trade = dict(result["trade"])
            trade["strategy_key"] = f"{branch.label}|live_paper|{scenario.key}"
            trade["branch_label"] = branch.label
            trade["gate_name"] = branch.gate_name
            trade["monitor_key"] = monitor_spec.key
            trade["monitor_history_count"] = decision["history_count"]
            trade["monitor_history_net_per_share_sum"] = decision["sum_net_per_share"]
            trade["monitor_history_avg_net_per_share"] = decision["avg_net_per_share"]
            trade["monitor_history_win_rate"] = decision["win_rate"]
            trade = enrich_monitor_trade(trade)
            trades.append(trade)
            ledger.append({**base_row, **monitor_fields, **trade_fields(trade), "decision_status": "filled"})
            equity = float(trade["equity_after"])
            daily_net += float(trade["net_pnl"])
            daily_count += 1
            last_exit = int(trade["exit_index"])

    summary = summarize_branch(branch, ledger, trades, shadow_audit, args, recent_start)
    return ledger, trades, summary


def ledger_base_row(
    branch: BranchSpec,
    order: dict[str, Any],
    equity: float,
    daily_net: float,
    eligible_shadow: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "branch_label": branch.label,
        "gate_name": branch.gate_name,
        "gate_pass": bool(order.get("gate_pass", False)),
        "session_date": str(order["session_date"]),
        "signal_time": order.get("signal_time", ""),
        "signal_index": int(order["signal_index"]),
        "side": str(order["side"]),
        "limit_price": float(order["limit_price"]),
        "target_per_share": branch.target,
        "stop_per_share": branch.stop,
        "max_hold_minutes": branch.max_hold,
        "equity_before_decision": round(equity, 6),
        "daily_net_before_decision": round(daily_net, 6),
        "eligible_shadow_count": len(eligible_shadow),
        "monitor_history_count": "",
        "monitor_history_net_per_share_sum": "",
        "monitor_history_avg_net_per_share": "",
        "monitor_history_win_rate": "",
        "monitor_warmup": "",
    }


def decision_fields(decision: dict[str, Any]) -> dict[str, Any]:
    return {
        "monitor_history_count": decision["history_count"],
        "monitor_history_net_per_share_sum": decision["sum_net_per_share"],
        "monitor_history_avg_net_per_share": decision["avg_net_per_share"],
        "monitor_history_win_rate": decision["win_rate"],
        "monitor_warmup": decision["warmup"],
    }


def trade_fields(trade: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "entry_time",
        "exit_time",
        "entry",
        "exit",
        "stop",
        "target",
        "shares",
        "desired_shares",
        "fill_fraction",
        "fill_bar_volume",
        "fill_bar_participation_used",
        "net_per_share",
        "net_pnl",
        "outcome",
        "hold_minutes",
        "fill_mode",
        "fill_wait_minutes",
    ]
    return {key: trade.get(key, "") for key in keys}


def summarize_branch(
    branch: BranchSpec,
    ledger: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    shadow_audit: dict[str, Any],
    args: argparse.Namespace,
    recent_start: date,
) -> dict[str, Any]:
    metrics = summarize_rows_rebased(trades, args.initial_capital)
    recent_metrics = summarize_rows_rebased(
        [trade for trade in trades if date.fromisoformat(str(trade["session_date"])) >= recent_start],
        args.initial_capital,
    )
    counts = Counter(str(row["decision_status"]) for row in ledger)
    row: dict[str, Any] = {
        "branch_label": branch.label,
        "gate_name": branch.gate_name,
        "target_per_share": branch.target,
        "stop_per_share": branch.stop,
        "max_hold_minutes": branch.max_hold,
        "ledger_rows": len(ledger),
        "shadow_filled_orders": int(shadow_audit.get("filled_orders", 0)),
    }
    for status in ("filled", "gate_blocked", "monitor_blocked", "overlap_blocked", "daily_stop_blocked", "missed_no_touch", "missed_after_touch", "skipped_liquidity"):
        row[f"{status}_rows"] = counts.get(status, 0)
    for key, value in metrics.items():
        row[f"deploy_{key}"] = round(value, 6) if isinstance(value, float) else value
    for key, value in recent_metrics.items():
        row[f"recent_{key}"] = round(value, 6) if isinstance(value, float) else value
    return row


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Live-Paper Decision Ledger",
        "",
        "## Summary",
        "",
        f"- label: `{summary['label']}`",
        f"- split date: `{summary['split_date']}`; deploy date: `{summary['deploy_date']}`",
        f"- scenario: fill-through {summary['scenario']['fill_through_cents']}c, participation {summary['scenario']['entry_participation_pct']}%, min fill {summary['scenario']['min_fill_fraction']}, exit adverse {summary['scenario']['exit_adverse_cents']}c",
        "",
        "| branch | trades | win | net | max DD | recent net | gate block | monitor block | overlap | miss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["branches"]:
        miss_count = int(row.get("missed_no_touch_rows", 0)) + int(row.get("missed_after_touch_rows", 0))
        lines.append(
            f"| `{row['branch_label']}` | {row['deploy_trades']} | {row['deploy_win_rate']:.1%} | "
            f"${row['deploy_total_net_pnl']:,.2f} | ${row['deploy_max_drawdown']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | {row['gate_blocked_rows']} | "
            f"{row['monitor_blocked_rows']} | {row['overlap_blocked_rows']} | {miss_count} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Every candidate order after deployment is represented in each branch ledger.",
            "- Gate, monitor, overlap, daily-stop, missed-fill, skipped-liquidity, and filled states are explicit.",
            "- Monitor fields show the history available at decision time.",
            "- This ledger is the preferred artifact for paper-trading reconciliation.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
