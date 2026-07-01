from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


try:
    from scripts.tqqq_live_config import (
        broker_remark_prefix_from_env,
        broker_remark_prefix_with_colon,
        normalize_broker_remark_prefix,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script execution path.
    from tqqq_live_config import (  # type: ignore
        broker_remark_prefix_from_env,
        broker_remark_prefix_with_colon,
        normalize_broker_remark_prefix,
    )


OPEN_ORDER_STATUSES = {"SUBMITTING", "SUBMITTED", "WAITING_SUBMIT", "FILLED_PART"}
BROKER_EXIT_TOKEN = "exit"
ORDER_REMARK_PREFIX = broker_remark_prefix_with_colon(broker_remark_prefix_from_env())


def main() -> int:
    global ORDER_REMARK_PREFIX
    parser = argparse.ArgumentParser(description="Reconcile local TQQQ paper lifecycle with Futu broker records.")
    parser.add_argument("--session-date", required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="Daily outer dir, e.g. data/live/tqqq_futu_sim_paper/YYYY-MM-DD.")
    parser.add_argument("--broker-dir", type=Path, help="Defaults to OUT_DIR/broker_sim or OUT_DIR/broker_real.")
    parser.add_argument("--broker-prefix", choices=("auto", "futu_sim", "futu_real"), default="auto")
    parser.add_argument("--order-remark-prefix", default=ORDER_REMARK_PREFIX.rstrip(":"))
    args = parser.parse_args()
    order_remark_prefix = normalize_broker_remark_prefix(args.order_remark_prefix)
    ORDER_REMARK_PREFIX = broker_remark_prefix_with_colon(order_remark_prefix)

    broker_dir = args.broker_dir or default_broker_dir(args.out_dir, args.broker_prefix)
    broker_prefix = resolve_broker_prefix(str(args.session_date), broker_dir, args.broker_prefix)
    report = reconcile(
        str(args.session_date),
        args.out_dir,
        broker_dir,
        broker_prefix,
        order_remark_prefix=order_remark_prefix,
    )
    report["rows"].to_csv(report["outputs"]["csv"], index=False)
    payload = {key: value for key, value in report.items() if key != "rows"}
    Path(report["outputs"]["json"]).write_text(json.dumps(to_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path(report["outputs"]["md"]).write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(to_jsonable(payload), indent=2, sort_keys=True))
    return 0


def reconcile(
    session_date: str,
    out_dir: Path,
    broker_dir: Path,
    broker_prefix: str = "futu_sim",
    *,
    order_remark_prefix: str | None = None,
) -> dict[str, Any]:
    global ORDER_REMARK_PREFIX
    ORDER_REMARK_PREFIX = broker_remark_prefix_with_colon(order_remark_prefix or broker_remark_prefix_from_env())
    local_signals = read_csv(out_dir / f"live_signal_candidates_{session_date}.csv")
    local_orders = read_csv(out_dir / f"paper_orders_{session_date}.csv")
    local_trades = read_csv(out_dir / f"paper_trades_{session_date}.csv")
    broker_plan = read_csv(broker_dir / f"{broker_prefix}_plan_{session_date}.csv")
    broker_orders = read_csv(broker_dir / f"{broker_prefix}_broker_orders_{session_date}.csv")
    broker_submit = read_csv(broker_dir / f"{broker_prefix}_submit_results_{session_date}.csv")
    broker_cancel = read_csv(broker_dir / f"{broker_prefix}_cancel_results_{session_date}.csv")
    broker_exit_decisions = read_csv(broker_dir / f"{broker_prefix}_exit_decisions_{session_date}.csv")
    broker_exit_submit = read_csv(broker_dir / f"{broker_prefix}_exit_submit_results_{session_date}.csv")

    keys = key_union(
        local_orders,
        local_trades,
        broker_plan,
        broker_submit,
        broker_cancel,
        broker_exit_decisions,
        broker_exit_submit,
        broker_orders_with_keys(broker_orders),
    )
    rows = [
        reconcile_key(
            key,
            local_signals,
            local_orders,
            local_trades,
            broker_plan,
            broker_orders,
            broker_submit,
            broker_cancel,
            broker_exit_decisions,
            broker_exit_submit,
        )
        for key in sorted(keys)
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = empty_reconciliation()
    summary = summarize(frame)
    outputs = {
        "csv": str(out_dir / f"broker_local_reconciliation_{session_date}.csv"),
        "json": str(out_dir / f"broker_local_reconciliation_{session_date}.json"),
        "md": str(out_dir / f"broker_local_reconciliation_{session_date}.md"),
    }
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "out_dir": str(out_dir),
        "broker_dir": str(broker_dir),
        "broker_prefix": broker_prefix,
        "order_remark_prefix": ORDER_REMARK_PREFIX.rstrip(":"),
        "summary": summary,
        "outputs": outputs,
        "rows": frame,
    }


def default_broker_dir(out_dir: Path, broker_prefix: str) -> Path:
    if broker_prefix == "futu_real":
        return out_dir / "broker_real"
    if broker_prefix == "futu_sim":
        return out_dir / "broker_sim"
    if (out_dir / "broker_sim").exists():
        return out_dir / "broker_sim"
    if (out_dir / "broker_real").exists():
        return out_dir / "broker_real"
    return out_dir / "broker_sim"


def resolve_broker_prefix(session_date: str, broker_dir: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    sim_markers = [
        broker_dir / f"futu_sim_summary_{session_date}.json",
        broker_dir / f"futu_sim_plan_{session_date}.csv",
        broker_dir / f"futu_sim_broker_orders_{session_date}.csv",
    ]
    real_markers = [
        broker_dir / f"futu_real_summary_{session_date}.json",
        broker_dir / f"futu_real_plan_{session_date}.csv",
        broker_dir / f"futu_real_broker_orders_{session_date}.csv",
    ]
    sim_exists = any(path.exists() for path in sim_markers)
    real_exists = any(path.exists() for path in real_markers)
    if real_exists and not sim_exists:
        return "futu_real"
    return "futu_sim"


def reconcile_key(
    key: str,
    local_signals: pd.DataFrame,
    local_orders: pd.DataFrame,
    local_trades: pd.DataFrame,
    broker_plan: pd.DataFrame,
    broker_orders: pd.DataFrame,
    broker_submit: pd.DataFrame,
    broker_cancel: pd.DataFrame,
    broker_exit_decisions: pd.DataFrame,
    broker_exit_submit: pd.DataFrame,
) -> dict[str, Any]:
    signal_rows = by_key(local_signals, key)
    local_order_rows = by_key(local_orders, key)
    local_trade_rows = by_key(local_trades, key)
    plan_rows = by_key(broker_plan, key)
    submit_rows = by_key(broker_submit, key)
    cancel_rows = by_key(broker_cancel, key)
    exit_decision_rows = by_key(broker_exit_decisions, key)
    exit_submit_rows = by_key(broker_exit_submit, key)
    broker_order_rows = broker_orders_by_key(broker_orders, key)

    signal = first_record(signal_rows)
    local_order = latest_record(local_order_rows, "event_time_utc")
    local_filled = latest_record(local_order_rows[local_order_rows.get("status", "").astype(str) == "filled"], "event_time_utc")
    local_submitted = latest_record(local_order_rows[local_order_rows.get("status", "").astype(str) == "submitted"], "event_time_utc")
    local_cancelled = latest_record(local_order_rows[local_order_rows.get("status", "").astype(str).str.contains("cancel", na=False)], "event_time_utc")
    local_trade = latest_record(local_trade_rows, "exit_time_utc")
    plan = first_record(plan_rows)
    submit = latest_record(submit_rows, "submitted_at_utc")
    cancel = latest_record(cancel_rows, "submitted_at_utc")
    exit_decision = latest_record(exit_decision_rows, "decided_at_utc")
    exit_submit = latest_record(exit_submit_rows, "submitted_at_utc")

    entry_orders = broker_order_rows[broker_order_rows.apply(lambda row: broker_order_kind(row) == "entry", axis=1)].copy()
    exit_orders = broker_order_rows[broker_order_rows.apply(lambda row: broker_order_kind(row) == "exit", axis=1)].copy()

    row = {
        "exec_order_key": key,
        "session_date": first_nonempty(
            plan.get("session_date"),
            local_order.get("session_date"),
            local_trade.get("session_date"),
            signal.get("session_date"),
        ),
        "signal_index": first_nonempty(
            plan.get("signal_index"),
            local_order.get("signal_index"),
            local_trade.get("signal_index"),
            signal.get("signal_index"),
        ),
        "code": first_nonempty(plan.get("code"), local_order.get("code"), local_trade.get("code"), signal.get("code")),
        "local_signal_rows": len(signal_rows),
        "local_order_events": len(local_order_rows),
        "local_submitted": bool(local_submitted),
        "local_filled": bool(local_filled),
        "local_cancelled": bool(local_cancelled),
        "local_closed": bool(local_trade),
        "local_final_order_status": local_order.get("status", ""),
        "local_qty": numeric_first(local_filled, local_submitted, plan, keys=("qty",)),
        "local_entry_price": numeric_first(local_filled, local_trade, local_submitted, keys=("fill_price", "entry_price", "price")),
        "local_submitted_at_utc": local_submitted.get("event_time_utc", ""),
        "local_filled_at_utc": local_filled.get("event_time_utc", ""),
        "local_cancel_reason": local_cancelled.get("note", ""),
        "local_exit_time_utc": local_trade.get("exit_time_utc", ""),
        "local_exit_reason": local_trade.get("exit_reason", ""),
        "local_exit_price": numeric_value(local_trade.get("exit_price")),
        "local_net_pnl": numeric_value(local_trade.get("net_pnl")),
        "broker_plan_present": bool(plan),
        "broker_submit_eligible": bool_value(plan.get("submit_eligible")),
        "broker_submit_block_reason": plan.get("submit_block_reason", ""),
        "broker_qty": numeric_value(plan.get("qty")),
        "broker_price": numeric_value(plan.get("price")),
        "broker_submit_actions": join_values(submit_rows, "action"),
        "broker_submit_ret_ok": any_ret_ok(submit_rows),
        "broker_submit_message": submit.get("message", ""),
        "broker_cancel_actions": join_values(cancel_rows, "action"),
        "broker_cancel_ret_ok": any_ret_ok(cancel_rows),
        "broker_cancel_message": cancel.get("message", ""),
        "broker_exit_decision_action": exit_decision.get("action", ""),
        "broker_exit_reason": exit_decision.get("exit_reason", ""),
        "broker_exit_decision_price": numeric_value(exit_decision.get("exit_price")),
        "broker_exit_submit_ret_ok": any_ret_ok(exit_submit_rows),
        "broker_entry_order_count": len(entry_orders),
        "broker_entry_statuses": order_statuses(entry_orders),
        "broker_entry_dealt_qty": sum_numeric(entry_orders, "dealt_qty"),
        "broker_entry_dealt_avg_price": weighted_avg(entry_orders, "dealt_avg_price", "dealt_qty"),
        "broker_exit_order_count": len(exit_orders),
        "broker_exit_statuses": order_statuses(exit_orders),
        "broker_exit_dealt_qty": sum_numeric(exit_orders, "dealt_qty"),
        "broker_exit_dealt_avg_price": weighted_avg(exit_orders, "dealt_avg_price", "dealt_qty"),
    }
    row["qty_diff_local_minus_broker_plan"] = numeric_diff(row["local_qty"], row["broker_qty"])
    row["entry_price_diff_local_minus_broker_plan"] = numeric_diff(row["local_entry_price"], row["broker_price"])
    row["entry_price_diff_local_minus_broker_fill"] = numeric_diff(row["local_entry_price"], row["broker_entry_dealt_avg_price"])
    row["exit_price_diff_local_minus_broker_fill"] = numeric_diff(row["local_exit_price"], row["broker_exit_dealt_avg_price"])
    row["reconciliation_status"] = reconciliation_status(row)
    return row


def reconciliation_status(row: dict[str, Any]) -> str:
    if not row["broker_plan_present"] and (row["local_order_events"] or row["local_closed"]):
        return "missing_broker_plan_for_local_order"
    if row["broker_plan_present"] and not row["local_order_events"] and not row["local_closed"]:
        if row["broker_submit_block_reason"]:
            return "broker_plan_blocked_no_local_order"
        return "broker_plan_without_local_order"
    if row["broker_submit_block_reason"] and row["local_submitted"]:
        return "broker_blocked_but_local_submitted"
    if row["broker_submit_ret_ok"] and not row["local_submitted"]:
        return "broker_submitted_without_local_submission"
    if row["local_filled"] and row["broker_entry_order_count"] and row["broker_entry_dealt_qty"] <= 0:
        return "local_filled_broker_not_dealt"
    if row["local_closed"] and row["broker_exit_order_count"] and row["broker_exit_dealt_qty"] <= 0:
        return "local_closed_broker_exit_not_dealt"
    if row["local_closed"] and row["broker_exit_dealt_qty"] > 0:
        return "both_closed_or_exit_dealt"
    if row["local_filled"] and row["broker_entry_dealt_qty"] > 0:
        return "both_entry_dealt"
    if row["local_cancelled"] and row["broker_cancel_ret_ok"]:
        return "both_cancelled"
    if row["local_submitted"] or row["broker_submit_ret_ok"]:
        return "submitted_or_pending"
    return "no_activity"


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "rows": 0,
            "local_submitted": 0,
            "local_filled": 0,
            "local_closed": 0,
            "broker_plan_rows": 0,
            "broker_submit_ok": 0,
            "broker_entry_dealt": 0,
            "broker_exit_dealt": 0,
            "status_counts": {},
        }
    return {
        "rows": int(len(frame)),
        "local_submitted": int(frame["local_submitted"].astype(bool).sum()),
        "local_filled": int(frame["local_filled"].astype(bool).sum()),
        "local_closed": int(frame["local_closed"].astype(bool).sum()),
        "broker_plan_rows": int(frame["broker_plan_present"].astype(bool).sum()),
        "broker_submit_eligible": int(frame["broker_submit_eligible"].astype(bool).sum()),
        "broker_submit_ok": int(frame["broker_submit_ret_ok"].astype(bool).sum()),
        "broker_entry_dealt": int((pd.to_numeric(frame["broker_entry_dealt_qty"], errors="coerce").fillna(0) > 0).sum()),
        "broker_exit_dealt": int((pd.to_numeric(frame["broker_exit_dealt_qty"], errors="coerce").fillna(0) > 0).sum()),
        "status_counts": frame["reconciliation_status"].value_counts(dropna=False).to_dict(),
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# TQQQ Broker vs Local Paper Reconciliation",
        "",
        f"- generated_at_utc: `{report['generated_at_utc']}`",
        f"- session_date: `{report['session_date']}`",
        f"- broker_prefix: `{report.get('broker_prefix', 'futu_sim')}`",
        f"- order_remark_prefix: `{report.get('order_remark_prefix', ORDER_REMARK_PREFIX.rstrip(':'))}`",
        f"- rows: `{summary['rows']}`",
        f"- local_submitted / filled / closed: `{summary.get('local_submitted', 0)} / {summary.get('local_filled', 0)} / {summary.get('local_closed', 0)}`",
        f"- broker_plan / submit_ok / entry_dealt / exit_dealt: `{summary.get('broker_plan_rows', 0)} / {summary.get('broker_submit_ok', 0)} / {summary.get('broker_entry_dealt', 0)} / {summary.get('broker_exit_dealt', 0)}`",
        "",
        "## Status Counts",
        "",
    ]
    for key, value in summary.get("status_counts", {}).items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Outputs", ""])
    for key, value in report["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def key_union(*frames: pd.DataFrame) -> set[str]:
    keys: set[str] = set()
    for frame in frames:
        if frame.empty or "exec_order_key" not in frame.columns:
            continue
        keys.update(frame["exec_order_key"].dropna().astype(str))
    return keys


def by_key(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    if frame.empty or "exec_order_key" not in frame.columns:
        return pd.DataFrame()
    return frame[frame["exec_order_key"].astype(str) == str(key)].copy()


def first_record(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {}
    return frame.iloc[0].to_dict()


def latest_record(frame: pd.DataFrame, time_column: str) -> dict[str, Any]:
    if frame.empty:
        return {}
    if time_column not in frame.columns:
        return frame.iloc[-1].to_dict()
    scoped = frame.copy()
    scoped["_sort_time"] = pd.to_datetime(scoped[time_column], utc=True, errors="coerce")
    scoped = scoped.sort_values("_sort_time", na_position="first")
    return scoped.drop(columns=["_sort_time"]).iloc[-1].to_dict()


def broker_orders_with_keys(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "remark" not in frame.columns:
        return pd.DataFrame()
    out = frame.copy()
    out["exec_order_key"] = out["remark"].map(parse_broker_exec_key)
    return out[out["exec_order_key"].astype(str) != ""].copy()


def broker_orders_by_key(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    keyed = broker_orders_with_keys(frame)
    return by_key(keyed, key)


def parse_broker_exec_key(remark: Any) -> str:
    value = str(remark or "")
    if not value.startswith(ORDER_REMARK_PREFIX):
        return ""
    rest = value[len(ORDER_REMARK_PREFIX) :]
    if not rest:
        return ""
    parts = rest.split(":")
    if parts[0] == BROKER_EXIT_TOKEN and len(parts) >= 2:
        return parts[1]
    return parts[0]


def broker_order_kind(row: pd.Series) -> str:
    remark = str(row.get("remark", ""))
    side = normalized_text(row.get("trd_side", row.get("side", "")))
    if f":{BROKER_EXIT_TOKEN}:" in remark or side == "SELL":
        return "exit"
    if side == "BUY":
        return "entry"
    return ""


def normalized_text(value: Any) -> str:
    return str(value or "").split(".")[-1].upper()


def order_statuses(frame: pd.DataFrame) -> str:
    if frame.empty or "order_status" not in frame.columns:
        return ""
    return "|".join(sorted(set(frame["order_status"].dropna().astype(str))))


def join_values(frame: pd.DataFrame, column: str) -> str:
    if frame.empty or column not in frame.columns:
        return ""
    return "|".join(str(value) for value in frame[column].dropna().astype(str).unique())


def any_ret_ok(frame: pd.DataFrame) -> bool:
    if frame.empty or "ret" not in frame.columns:
        return False
    ret = pd.to_numeric(frame["ret"], errors="coerce")
    return bool((ret == 0).any())


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def numeric_value(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def numeric_first(*records: dict[str, Any], keys: tuple[str, ...]) -> float:
    for record in records:
        for key in keys:
            value = numeric_value(record.get(key))
            if math.isfinite(value):
                return value
    return math.nan


def sum_numeric(frame: pd.DataFrame, column: str) -> float:
    if frame.empty or column not in frame.columns:
        return 0.0
    return float(pd.to_numeric(frame[column], errors="coerce").fillna(0).sum())


def weighted_avg(frame: pd.DataFrame, value_column: str, weight_column: str) -> float:
    if frame.empty or value_column not in frame.columns or weight_column not in frame.columns:
        return math.nan
    values = pd.to_numeric(frame[value_column], errors="coerce")
    weights = pd.to_numeric(frame[weight_column], errors="coerce").fillna(0)
    mask = values.notna() & (weights > 0)
    if not mask.any():
        return math.nan
    return float((values[mask] * weights[mask]).sum() / weights[mask].sum())


def numeric_diff(left: Any, right: Any) -> float:
    left_value = numeric_value(left)
    right_value = numeric_value(right)
    if not math.isfinite(left_value) or not math.isfinite(right_value):
        return math.nan
    return round(left_value - right_value, 6)


def first_nonempty(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, float) and math.isnan(value):
            continue
        if str(value) == "" or str(value).lower() == "nan":
            continue
        return value
    return ""


def empty_reconciliation() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "exec_order_key",
            "session_date",
            "signal_index",
            "code",
            "local_signal_rows",
            "local_order_events",
            "local_submitted",
            "local_filled",
            "local_cancelled",
            "local_closed",
            "broker_plan_present",
            "broker_submit_eligible",
            "broker_submit_ret_ok",
            "broker_entry_dealt_qty",
            "broker_exit_dealt_qty",
            "reconciliation_status",
        ]
    )


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
