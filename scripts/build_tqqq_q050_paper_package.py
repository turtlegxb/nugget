from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_scalps import round_cent  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_action_score_nested_gate_20260629_v1"
    / "fixed_action_score_high_q0.50_orders.csv"
)
DEFAULT_REPLAY_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_action_score_fixed_q050_preregistered_replay_20260629_v1"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_action_score_q050_paper_package_20260629_v1"

ET = ZoneInfo("America/New_York")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build q0.50 paper/online replay package.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--replay-dir", type=Path, default=DEFAULT_REPLAY_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--output-prefix", default="q050")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_rth_sessions(args.data)
    orders = load_orders(args.orders)
    replay = load_replay(args.replay_dir, args.output_prefix)

    tickets = build_tickets(orders, replay, sessions, args)
    daily_plan = build_daily_plan(replay)
    template_fields = live_log_fields()
    dictionary = field_dictionary()

    outputs = {
        "paper_order_tickets_csv": args.out_dir / "q050_paper_order_tickets.csv",
        "paper_daily_plan_csv": args.out_dir / "q050_paper_daily_plan.csv",
        "paper_live_log_template_csv": args.out_dir / "q050_paper_live_log_template.csv",
        "paper_field_dictionary_csv": args.out_dir / "q050_paper_field_dictionary.csv",
        "summary_json": args.out_dir / "q050_paper_package_summary.json",
        "report": args.out_dir / "q050_paper_readiness_report.md",
    }
    write_csv(outputs["paper_order_tickets_csv"], tickets)
    write_csv(outputs["paper_daily_plan_csv"], daily_plan)
    write_header_only_csv(outputs["paper_live_log_template_csv"], template_fields)
    write_csv(outputs["paper_field_dictionary_csv"], dictionary)

    summary = summarize_package(args, tickets, daily_plan, replay, outputs)
    outputs["summary_json"].write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    outputs["report"].write_text(write_report(summary), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame["signal_index"] = pd.to_numeric(frame["signal_index"], errors="raise").astype(int)
    frame["limit_price"] = pd.to_numeric(frame["limit_price"], errors="raise")
    frame = frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    frame = frame.copy()
    frame["order_id"] = range(1, len(frame) + 1)
    return frame


def load_replay(replay_dir: Path, prefix: str) -> dict[str, Any]:
    order_ledger = pd.read_csv(replay_dir / f"{prefix}_order_decision_ledger.csv")
    daily_ledger = pd.read_csv(replay_dir / f"{prefix}_daily_decision_ledger.csv")
    summary = json.loads((replay_dir / f"{prefix}_preregistered_replay_summary.json").read_text(encoding="utf-8"))
    base = order_ledger[order_ledger["replay_mode"] == "base"].copy()
    conservative = order_ledger[order_ledger["replay_mode"] == "conservative_same_bar"].copy()
    return {
        "order_ledger": order_ledger,
        "daily_ledger": daily_ledger,
        "summary": summary,
        "base_by_order": {int(row["order_id"]): row for _, row in base.iterrows()},
        "conservative_by_order": {int(row["order_id"]): row for _, row in conservative.iterrows()},
    }


def build_tickets(
    orders: pd.DataFrame,
    replay: dict[str, Any],
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for order in orders.to_dict("records"):
        order_id = int(order["order_id"])
        base = replay["base_by_order"][order_id]
        conservative = replay["conservative_by_order"][order_id]
        session = sessions[str(order["session_date"])]
        signal_index = int(order["signal_index"])
        timeout = int(order["entry_timeout_bars"])
        first_fill_index = signal_index + 1
        last_fill_index = min(len(session) - 1, signal_index + timeout)
        submit_time = session.timestamp[first_fill_index] if first_fill_index < len(session) else ""
        cancel_after = session.timestamp[last_fill_index] if first_fill_index < len(session) else ""
        side = str(order["side"])
        limit_price = float(order["limit_price"])
        target_distance = float(order["wf_target_per_share"])
        stop_distance = float(order["wf_stop_per_share"])
        if side == "long":
            target_price = round_cent(limit_price + target_distance)
            stop_price = round_cent(limit_price - stop_distance)
        else:
            target_price = round_cent(limit_price - target_distance)
            stop_price = round_cent(limit_price + stop_distance)
        planned_shares = planned_share_count(order, base, args)
        rows.append(
            {
                "ticket_id": f"Q050-{str(order['session_date']).replace('-', '')}-{order_id:04d}",
                "order_id": order_id,
                "session_date": str(order["session_date"]),
                "symbol": "TQQQ",
                "side": side,
                "strategy": "q0.45_action_policy_action_score_q0.50_t0.65_s0.25_h45",
                "paper_status": "historical_replay_ticket",
                "signal_time_utc": str(order["signal_time"]),
                "signal_time_et": to_et(str(order["signal_time"])),
                "signal_index": signal_index,
                "submit_not_before_utc": submit_time,
                "submit_not_before_et": to_et(submit_time),
                "cancel_after_utc": cancel_after,
                "cancel_after_et": to_et(cancel_after),
                "entry_timeout_bars": timeout,
                "order_type": "limit_buy" if side == "long" else "limit_sell_short",
                "limit_price": round(limit_price, 6),
                "target_price": round(target_price, 6),
                "stop_price": round(stop_price, 6),
                "target_per_share": round(target_distance, 6),
                "stop_per_share": round(stop_distance, 6),
                "max_hold_minutes": int(order["wf_max_hold_minutes"]),
                "offline_fill_through_cents": round(float(order.get("ml_fill_through_cents", 3.0)), 6),
                "action_score": round(float(order["action_score"]), 6),
                "action_threshold": round(float(order["action_threshold"]), 6),
                "gate_name": "action_score_train_window_q0.50",
                "gate_pass": True,
                "wf_fold": int(order["wf_fold"]) if is_number(order.get("wf_fold")) else "",
                "wf_train_start": str(order.get("wf_train_start", "")),
                "wf_train_end": str(order.get("wf_train_end", "")),
                "wf_test_start": str(order.get("wf_test_start", "")),
                "wf_test_end": str(order.get("wf_test_end", "")),
                "equity_before": float(base["equity_before"]) if is_number(base.get("equity_before")) else "",
                "daily_net_before": float(base["daily_net_before"]) if is_number(base.get("daily_net_before")) else "",
                "planned_shares": planned_shares,
                "planned_notional": round(planned_shares * limit_price, 2),
                "sizing_rule": "min(daily_loss_remaining risk shares, cash shares) * position_scale",
                "base_decision_status": str(base["decision_status"]),
                "base_entry_time_utc": value_or_blank(base.get("entry_time")),
                "base_entry_time_et": to_et(value_or_blank(base.get("entry_time"))),
                "base_exit_time_utc": value_or_blank(base.get("exit_time")),
                "base_exit_time_et": to_et(value_or_blank(base.get("exit_time"))),
                "base_outcome": value_or_blank(base.get("outcome")),
                "base_net_pnl": value_or_blank(base.get("net_pnl")),
                "conservative_decision_status": str(conservative["decision_status"]),
                "conservative_entry_time_utc": value_or_blank(conservative.get("entry_time")),
                "conservative_entry_time_et": to_et(value_or_blank(conservative.get("entry_time"))),
                "conservative_exit_time_utc": value_or_blank(conservative.get("exit_time")),
                "conservative_exit_time_et": to_et(value_or_blank(conservative.get("exit_time"))),
                "conservative_outcome": value_or_blank(conservative.get("outcome")),
                "conservative_net_pnl": value_or_blank(conservative.get("net_pnl")),
                "same_bar_target_deferred": boolify(conservative.get("same_bar_target_deferred")),
                "same_bar_stop_taken": boolify(conservative.get("same_bar_stop_taken")),
                "same_bar_both_hit": boolify(conservative.get("same_bar_both_hit")),
                "paper_required_fill_evidence": "broker fill timestamp and fill price",
                "paper_same_bar_policy": "do not credit same-bar target without broker/tick ordering evidence",
                "paper_exit_instruction": "submit/track target and stop after fill; force time exit after max_hold_minutes",
            }
        )
    return rows


def planned_share_count(order: dict[str, Any], ledger_row: pd.Series, args: argparse.Namespace) -> int:
    equity_before = float(ledger_row["equity_before"]) if is_number(ledger_row.get("equity_before")) else float(args.initial_capital)
    daily_net_before = float(ledger_row["daily_net_before"]) if is_number(ledger_row.get("daily_net_before")) else 0.0
    stop_distance = float(order["wf_stop_per_share"])
    limit_price = float(order["limit_price"])
    commission_per_share = 2.0 * float(args.commission_per_share_side)
    remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net_before)
    max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(limit_price + float(args.commission_per_share_side), 1e-9))
    position_scale = float(order.get("wf_position_scale", order.get("position_scale", 1.0)))
    if not math.isfinite(position_scale):
        position_scale = 1.0
    return math.floor(max(0, min(max_risk_shares, max_capital_shares)) * max(0.0, position_scale))


def build_daily_plan(replay: dict[str, Any]) -> list[dict[str, Any]]:
    daily = replay["daily_ledger"].copy()
    base = daily[daily["replay_mode"] == "base"].copy()
    conservative = daily[daily["replay_mode"] == "conservative_same_bar"].copy()
    conservative_by_date = {str(row["session_date"]): row for _, row in conservative.iterrows()}
    rows: list[dict[str, Any]] = []
    for _, row in base.iterrows():
        session_date = str(row["session_date"])
        cons = conservative_by_date.get(session_date)
        rows.append(
            {
                "session_date": session_date,
                "symbol": "TQQQ",
                "strategy": "q0.45_action_policy_action_score_q0.50_t0.65_s0.25_h45",
                "selected_orders": int(row["selected_orders"]),
                "submitted_orders_base": int(row["submitted_orders"]),
                "filled_trades_base": int(row["filled_trades"]),
                "missed_no_fill_base": int(row["missed_no_fill"]),
                "blocked_orders_base": int(row["blocked_orders"]),
                "same_bar_target_deferred_conservative": int(cons["same_bar_target_deferred"]) if cons is not None else "",
                "daily_net_pnl_base": float(row["daily_net_pnl"]),
                "ending_equity_base": float(row["ending_equity"]),
                "daily_loss_stop_triggered_base": boolify(row["daily_loss_stop_triggered"]),
                "paper_day_instruction": (
                    "monitor fixed q0.50 signal stream; submit ticket rows if present"
                    if int(row["selected_orders"])
                    else "no historical q0.50 ticket for this session"
                ),
            }
        )
    return rows


def live_log_fields() -> list[str]:
    return [
        "paper_run_id",
        "ticket_id",
        "session_date",
        "decision_timestamp_utc",
        "signal_time_utc",
        "action_score",
        "action_threshold",
        "gate_pass",
        "submitted_limit_price",
        "submitted_shares",
        "order_submit_timestamp_utc",
        "order_status_sequence",
        "fill_timestamp_utc",
        "fill_price",
        "partial_fill_quantity",
        "cancel_timestamp_utc",
        "cancel_reason",
        "target_price",
        "stop_price",
        "max_hold_exit_timestamp_utc",
        "exit_timestamp_utc",
        "exit_price",
        "exit_reason",
        "gross_per_share",
        "commission_per_share",
        "net_pnl",
        "daily_realized_pnl_after_exit",
        "daily_loss_stop_triggered",
        "manual_intervention",
        "skip_reason",
        "same_bar_ordering_evidence",
        "notes",
    ]


def field_dictionary() -> list[dict[str, str]]:
    return [
        {"field": "ticket_id", "applies_to": "ticket/log", "description": "Stable order identifier for replay and paper tracking."},
        {"field": "submit_not_before_utc", "applies_to": "ticket", "description": "First eligible 1m bar after the signal bar; offline fill search starts here."},
        {"field": "cancel_after_utc", "applies_to": "ticket", "description": "Last eligible entry-timeout bar in the historical replay."},
        {"field": "offline_fill_through_cents", "applies_to": "ticket", "description": "Historical replay requires price to trade through limit by this amount; live paper should use broker fill evidence."},
        {"field": "planned_shares", "applies_to": "ticket", "description": "Shares from the frozen capital/risk sizing formula using equity and daily PnL before the order."},
        {"field": "same_bar_ordering_evidence", "applies_to": "log", "description": "Broker or tick evidence required when entry and target/stop occur in the same 1m bar."},
        {"field": "order_status_sequence", "applies_to": "log", "description": "Chronological broker states, e.g. submitted > partially_filled > filled > exit_submitted > closed."},
        {"field": "skip_reason", "applies_to": "log", "description": "Required if a pre-registered ticket was not submitted in paper."},
        {"field": "manual_intervention", "applies_to": "log", "description": "Required boolean/text flag for any human override."},
    ]


def summarize_package(
    args: argparse.Namespace,
    tickets: list[dict[str, Any]],
    daily_plan: list[dict[str, Any]],
    replay: dict[str, Any],
    outputs: dict[str, Path],
) -> dict[str, Any]:
    selected = len(tickets)
    base_filled = sum(1 for row in tickets if row["base_decision_status"] == "filled")
    base_missed = sum(1 for row in tickets if row["base_decision_status"] == "submitted_no_fill")
    conservative_deferred = sum(1 for row in tickets if row["same_bar_target_deferred"])
    validation = replay["summary"]["base"]["validation"]
    recent = replay["summary"]["base"]["recent"]
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "strategy": "q0.45 action-policy + action_score train-window q0.50 drop gate + t0.65/s0.25/h45",
        "inputs": {
            "data": str(args.data),
            "orders": str(args.orders),
            "replay_dir": str(args.replay_dir),
        },
        "counts": {
            "ticket_rows": selected,
            "daily_plan_rows": len(daily_plan),
            "historical_filled_base": base_filled,
            "historical_missed_base": base_missed,
            "conservative_same_bar_target_deferred": conservative_deferred,
        },
        "validation": {
            "trades": int(validation["trades"]),
            "win_rate": float(validation["win_rate"]),
            "net_pnl": float(validation["total_net_pnl"]),
            "max_drawdown": float(validation["max_drawdown"]),
            "avg_monthly_net_pnl": float(replay["summary"]["base"]["validation_avg_monthly_net_pnl"]),
        },
        "recent": {
            "trades": int(recent["trades"]),
            "win_rate": float(recent["win_rate"]),
            "net_pnl": float(recent["total_net_pnl"]),
        },
        "readiness": {
            "historical_execution_package_created": True,
            "base_replay_matches_original": replay["summary"]["base_vs_original"].get("diff_rows") == 0,
            "conservative_same_bar_included": True,
            "paper_manual_log_template_created": True,
            "online_signal_generation_frozen": False,
            "live_trading_ready": False,
        },
        "remaining_gaps": [
            "Future paper trading still needs the frozen signal/model pipeline to generate new q0.50 tickets as-of each live decision time.",
            "Broker fill timestamps and order status sequences must be captured during paper trading.",
            "Same-bar target credit must use broker/tick ordering evidence, not 1m OHLC inference.",
        ],
        "outputs": {key: str(value) for key, value in outputs.items()},
    }


def write_report(summary: dict[str, Any]) -> str:
    counts = summary["counts"]
    validation = summary["validation"]
    recent = summary["recent"]
    readiness = summary["readiness"]
    lines = [
        "# TQQQ q0.50 Paper / Online Replay Package",
        "",
        "## Scope",
        "",
        "- Uses fixed q0.50 historical selected orders.",
        "- Generates paper order tickets, day-level plan, live logging template, and field dictionary.",
        "- Does not retrain, reselect, or scan thresholds.",
        "- This is an execution-readiness package, not live approval.",
        "",
        "## Historical Ticket Counts",
        "",
        f"- ticket rows: {counts['ticket_rows']}",
        f"- base filled: {counts['historical_filled_base']}",
        f"- base missed/no fill: {counts['historical_missed_base']}",
        f"- conservative same-bar target deferred: {counts['conservative_same_bar_target_deferred']}",
        "",
        "## Core Metrics",
        "",
        f"- validation trades: {validation['trades']}",
        f"- validation win: {validation['win_rate']:.1%}",
        f"- validation net: ${validation['net_pnl']:,.2f}",
        f"- validation avg monthly net: ${validation['avg_monthly_net_pnl']:,.2f}",
        f"- validation max drawdown: ${validation['max_drawdown']:,.2f}",
        f"- recent trades: {recent['trades']}",
        f"- recent win: {recent['win_rate']:.1%}",
        f"- recent net: ${recent['net_pnl']:,.2f}",
        "",
        "## Readiness",
        "",
    ]
    for key, value in readiness.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Remaining Gaps",
            "",
        ]
    )
    for gap in summary["remaining_gaps"]:
        lines.append(f"- {gap}")
    lines.extend(["", "## Outputs", ""])
    for label, path in summary["outputs"].items():
        lines.append(f"- {label}: `{path}`")
    return "\n".join(lines) + "\n"


def to_et(value: str) -> str:
    if not value:
        return ""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(ET).isoformat()


def is_number(value: Any) -> bool:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(parsed)


def value_or_blank(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def boolify(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    if is_number(value):
        return bool(int(float(value)))
    return False


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_header_only_csv(path: Path, fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)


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
