#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


try:
    from scripts.tqqq_live_config import broker_remark_prefix_from_env, broker_remark_prefix_with_colon
except ModuleNotFoundError:  # pragma: no cover - direct script execution path.
    from tqqq_live_config import broker_remark_prefix_from_env, broker_remark_prefix_with_colon  # type: ignore


ORDER_REMARK_PREFIX = broker_remark_prefix_with_colon(broker_remark_prefix_from_env())
MUTATION_ACTIONS = {"place_order", "place_exit_order", "cancel_order", "cancel_stale_entry_timeout"}
MUTATION_SAMPLE_COLUMNS = [
    "source",
    "action",
    "session_date",
    "exec_order_key",
    "remark",
    "ret",
    "message",
    "order_id",
    "order_id_ex",
]
DEFAULT_COLUMNS = [
    "exec_order_key",
    "session_date",
    "signal_index",
    "code",
    "local_order_events",
    "local_submitted",
    "local_filled",
    "local_closed",
    "broker_plan_present",
    "broker_submit_actions",
    "broker_submit_ret_ok",
    "broker_cancel_actions",
    "broker_cancel_ret_ok",
    "broker_exit_reason",
    "broker_exit_submit_ret_ok",
    "broker_entry_order_count",
    "broker_entry_statuses",
    "broker_exit_order_count",
    "broker_exit_statuses",
    "ledger_rows",
    "mutation_rows",
    "attribution_ok",
    "unattributed_mutation_rows",
    "reconciliation_status",
]


def main() -> int:
    global ORDER_REMARK_PREFIX
    parser = argparse.ArgumentParser(description="Build a one-row-per-order blotter for one TQQQ REAL daily run.")
    parser.add_argument("--session-date", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--broker-dir", type=Path)
    parser.add_argument("--order-remark-prefix", default=ORDER_REMARK_PREFIX.rstrip(":"))
    args = parser.parse_args()
    ORDER_REMARK_PREFIX = broker_remark_prefix_with_colon(args.order_remark_prefix)

    report = build_blotter(
        str(args.session_date),
        args.out_dir,
        broker_dir=args.broker_dir,
        order_remark_prefix=args.order_remark_prefix,
    )
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"real_order_blotter_{args.session_date}"
    csv_path = out_dir / f"{stem}.csv"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    report["rows"].to_csv(csv_path, index=False)
    payload = {key: value for key, value in report.items() if key != "rows"}
    payload["outputs"] = {"csv": str(csv_path), "json": str(json_path), "md": str(md_path)}
    json_path.write_text(json.dumps(to_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(to_jsonable(payload), indent=2, sort_keys=True))
    return 0


def build_blotter(
    session_date: str,
    out_dir: Path,
    *,
    broker_dir: Path | None = None,
    order_remark_prefix: str | None = None,
) -> dict[str, Any]:
    global ORDER_REMARK_PREFIX
    ORDER_REMARK_PREFIX = broker_remark_prefix_with_colon(order_remark_prefix or broker_remark_prefix_from_env())
    broker_dir = broker_dir or out_dir / "broker_real"
    paths = {
        "local_orders": out_dir / f"paper_orders_{session_date}.csv",
        "local_trades": out_dir / f"paper_trades_{session_date}.csv",
        "broker_plan": broker_dir / f"futu_real_plan_{session_date}.csv",
        "broker_orders": broker_dir / f"futu_real_broker_orders_{session_date}.csv",
        "broker_submit": broker_dir / f"futu_real_submit_results_{session_date}.csv",
        "broker_cancel": broker_dir / f"futu_real_cancel_results_{session_date}.csv",
        "broker_exit_decisions": broker_dir / f"futu_real_exit_decisions_{session_date}.csv",
        "broker_exit_submit": broker_dir / f"futu_real_exit_submit_results_{session_date}.csv",
        "broker_ledger": broker_dir / "futu_real_local_ledger.csv",
        "reconciliation": out_dir / f"broker_local_reconciliation_{session_date}.csv",
    }
    frames = {name: read_csv(path) for name, path in paths.items()}
    broker_orders = broker_orders_with_keys(frames["broker_orders"])
    keys = key_union(
        frames["local_orders"],
        frames["local_trades"],
        frames["broker_plan"],
        frames["broker_submit"],
        frames["broker_cancel"],
        frames["broker_exit_decisions"],
        frames["broker_exit_submit"],
        frames["broker_ledger"],
        frames["reconciliation"],
        broker_orders,
    )
    rows = [
        blotter_row(key, session_date, frames, broker_orders)
        for key in sorted(keys)
    ]
    row_frame = pd.DataFrame(rows, columns=DEFAULT_COLUMNS) if rows else pd.DataFrame(columns=DEFAULT_COLUMNS)
    source_mutations = source_mutation_rows(
        {
            "broker_submit": frames["broker_submit"],
            "broker_cancel": frames["broker_cancel"],
            "broker_exit_submit": frames["broker_exit_submit"],
            "broker_ledger": frames["broker_ledger"],
        },
        session_date=session_date,
    )
    duplicate_entry_keys = duplicate_successful_action_keys(frames["broker_submit"], "place_order", session_date=session_date)
    duplicate_exit_keys = duplicate_successful_action_keys(frames["broker_exit_submit"], "place_exit_order", session_date=session_date)
    unattributed_mask = (
        ~source_mutations.apply(mutation_row_attributed, axis=1)
        if not source_mutations.empty
        else pd.Series(dtype=bool)
    )
    unattributed = int(unattributed_mask.sum()) if not source_mutations.empty else 0
    unscoped_mutations = source_unscoped_mutation_rows(
        {
            "broker_submit": frames["broker_submit"],
            "broker_cancel": frames["broker_cancel"],
            "broker_exit_submit": frames["broker_exit_submit"],
            "broker_ledger": frames["broker_ledger"],
        }
    )
    summary = {
        "rows": int(len(row_frame)),
        "local_submitted": int(bool_sum(row_frame, "local_submitted")),
        "local_filled": int(bool_sum(row_frame, "local_filled")),
        "local_closed": int(bool_sum(row_frame, "local_closed")),
        "broker_submit_ok": int(bool_sum(row_frame, "broker_submit_ret_ok")),
        "broker_exit_submit_ok": int(bool_sum(row_frame, "broker_exit_submit_ret_ok")),
        "mutation_rows": int(len(source_mutations)),
        "mutation_rows_by_source": mutation_rows_by_source(source_mutations),
        "unscoped_mutation_rows": int(len(unscoped_mutations)),
        "unscoped_mutation_rows_by_source": mutation_rows_by_source(unscoped_mutations),
        "unscoped_mutation_samples": mutation_samples(unscoped_mutations),
        "session_scoping_ok": bool(unscoped_mutations.empty),
        "unattributed_mutation_rows": unattributed,
        "unattributed_mutation_samples": mutation_samples(source_mutations[unattributed_mask]) if unattributed else [],
        "attribution_ok": bool(unattributed == 0),
        "duplicate_successful_entry_submit_keys": duplicate_entry_keys,
        "duplicate_successful_exit_submit_keys": duplicate_exit_keys,
        "mutation_keys_unique": bool(not duplicate_entry_keys and not duplicate_exit_keys),
        "reconciliation_status_counts": row_frame["reconciliation_status"].value_counts(dropna=False).to_dict()
        if "reconciliation_status" in row_frame
        else {},
    }
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "out_dir": str(out_dir),
        "broker_dir": str(broker_dir),
        "order_remark_prefix": ORDER_REMARK_PREFIX,
        "summary": summary,
        "inputs": {name: str(path) for name, path in paths.items()},
        "rows": row_frame,
    }


def blotter_row(session_key: str, session_date: str, frames: dict[str, pd.DataFrame], broker_orders: pd.DataFrame) -> dict[str, Any]:
    local_orders = by_key(frames["local_orders"], session_key)
    local_trades = by_key(frames["local_trades"], session_key)
    broker_plan = by_key(frames["broker_plan"], session_key)
    broker_submit = by_key(frames["broker_submit"], session_key)
    broker_cancel = by_key(frames["broker_cancel"], session_key)
    broker_exit_decisions = by_key(frames["broker_exit_decisions"], session_key)
    broker_exit_submit = by_key(frames["broker_exit_submit"], session_key)
    broker_ledger = by_key(frames["broker_ledger"], session_key)
    reconciliation = by_key(frames["reconciliation"], session_key)
    keyed_orders = by_key(broker_orders, session_key)
    entry_orders = keyed_orders[keyed_orders.apply(lambda row: broker_order_kind(row) == "entry", axis=1)].copy()
    exit_orders = keyed_orders[keyed_orders.apply(lambda row: broker_order_kind(row) == "exit", axis=1)].copy()
    latest_local = latest_record(local_orders, "event_time_utc")
    latest_trade = latest_record(local_trades, "exit_time_utc")
    plan = first_record(broker_plan)
    exit_decision = latest_record(broker_exit_decisions, "decided_at_utc")
    recon = first_record(reconciliation)
    mutation_rows = pd.concat([broker_submit, broker_cancel, broker_exit_submit, broker_ledger], ignore_index=True, sort=False)
    mutation_rows = mutation_rows[mutation_rows.get("action", pd.Series(dtype=str)).fillna("").astype(str).isin(MUTATION_ACTIONS)].copy()
    unattributed = int((~mutation_rows.apply(mutation_row_attributed, axis=1)).sum()) if not mutation_rows.empty else 0
    return {
        "exec_order_key": session_key,
        "session_date": first_nonempty(
            latest_local.get("session_date"),
            latest_trade.get("session_date"),
            plan.get("session_date"),
            recon.get("session_date"),
            session_date,
        ),
        "signal_index": first_nonempty(latest_local.get("signal_index"), latest_trade.get("signal_index"), plan.get("signal_index"), recon.get("signal_index")),
        "code": first_nonempty(latest_local.get("code"), latest_trade.get("code"), plan.get("code"), recon.get("code")),
        "local_order_events": int(len(local_orders)),
        "local_submitted": status_present(local_orders, "submitted"),
        "local_filled": status_present(local_orders, "filled"),
        "local_closed": bool(len(local_trades)),
        "broker_plan_present": bool(len(broker_plan)),
        "broker_submit_actions": join_values(broker_submit, "action"),
        "broker_submit_ret_ok": any_ret_ok(broker_submit),
        "broker_cancel_actions": join_values(broker_cancel, "action"),
        "broker_cancel_ret_ok": any_ret_ok(broker_cancel),
        "broker_exit_reason": exit_decision.get("exit_reason", ""),
        "broker_exit_submit_ret_ok": any_ret_ok(broker_exit_submit),
        "broker_entry_order_count": int(len(entry_orders)),
        "broker_entry_statuses": order_statuses(entry_orders),
        "broker_exit_order_count": int(len(exit_orders)),
        "broker_exit_statuses": order_statuses(exit_orders),
        "ledger_rows": int(len(broker_ledger)),
        "mutation_rows": int(len(mutation_rows)),
        "attribution_ok": bool(unattributed == 0),
        "unattributed_mutation_rows": unattributed,
        "reconciliation_status": recon.get("reconciliation_status", ""),
    }


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def source_mutation_rows(frames: dict[str, pd.DataFrame], *, session_date: str) -> pd.DataFrame:
    scoped: list[pd.DataFrame] = []
    for source, frame in frames.items():
        if frame.empty or "action" not in frame.columns:
            continue
        item = scoped_session_rows(frame, session_date)
        item["source"] = source
        scoped.append(item)
    if not scoped:
        return pd.DataFrame()
    combined = pd.concat(scoped, ignore_index=True, sort=False)
    return combined[combined["action"].fillna("").astype(str).isin(MUTATION_ACTIONS)].copy()


def source_unscoped_mutation_rows(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    unscoped: list[pd.DataFrame] = []
    for source, frame in frames.items():
        if frame.empty or "action" not in frame.columns:
            continue
        actions = frame["action"].fillna("").astype(str)
        mutations = frame[actions.isin(MUTATION_ACTIONS)].copy()
        if mutations.empty:
            continue
        if "session_date" not in mutations.columns:
            item = mutations.copy()
        else:
            session_values = mutations["session_date"].fillna("").astype(str)
            item = mutations[session_values == ""].copy()
        if item.empty:
            continue
        item["source"] = source
        unscoped.append(item)
    if not unscoped:
        return pd.DataFrame()
    return pd.concat(unscoped, ignore_index=True, sort=False)


def mutation_rows_by_source(frame: pd.DataFrame) -> dict[str, int]:
    if frame.empty or "source" not in frame.columns:
        return {}
    return {str(key): int(value) for key, value in frame["source"].fillna("").astype(str).value_counts().sort_index().items()}


def mutation_samples(frame: pd.DataFrame, limit: int = 10) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    samples: list[dict[str, Any]] = []
    for row in frame.head(limit).to_dict("records"):
        sample: dict[str, Any] = {}
        for column in MUTATION_SAMPLE_COLUMNS:
            value = row.get(column, "")
            sample[column] = sample_value(value)
        samples.append(sample)
    return samples


def sample_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value) if value != "" else ""


def scoped_session_rows(frame: pd.DataFrame, session_date: str) -> pd.DataFrame:
    if frame.empty or "session_date" not in frame.columns:
        return frame.copy()
    return frame[frame["session_date"].fillna("").astype(str) == str(session_date)].copy()


def duplicate_successful_action_keys(frame: pd.DataFrame, action: str, *, session_date: str) -> list[str]:
    if frame.empty or "action" not in frame.columns or "ret" not in frame.columns:
        return []
    scoped = scoped_session_rows(frame, session_date)
    actions = scoped["action"].fillna("").astype(str)
    ret = pd.to_numeric(scoped["ret"], errors="coerce")
    successful = scoped[actions.eq(action) & ret.eq(0)].copy()
    if successful.empty:
        return []
    keys = [parse_exec_order_key(row.get("remark")) for _, row in successful.iterrows() if mutation_row_attributed(row)]
    counts = Counter(key for key in keys if key)
    return sorted(key for key, count in counts.items() if count > 1)


def key_union(*frames: pd.DataFrame) -> set[str]:
    keys: set[str] = set()
    for frame in frames:
        if frame.empty or "exec_order_key" not in frame.columns:
            continue
        keys.update(value for value in frame["exec_order_key"].dropna().astype(str) if value)
    return keys


def by_key(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    if frame.empty or "exec_order_key" not in frame.columns:
        return pd.DataFrame()
    return frame[frame["exec_order_key"].astype(str) == str(key)].copy()


def first_record(frame: pd.DataFrame) -> dict[str, Any]:
    return {} if frame.empty else frame.iloc[0].to_dict()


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
    out["exec_order_key"] = out["remark"].map(parse_exec_order_key)
    return out[out["exec_order_key"].astype(str) != ""].copy()


def parse_exec_order_key(value: Any) -> str:
    remark = str(value or "")
    if not remark.startswith(ORDER_REMARK_PREFIX):
        return ""
    rest = remark[len(ORDER_REMARK_PREFIX) :]
    parts = rest.split(":")
    if parts[0] == "exit" and len(parts) >= 2:
        return parts[1]
    return parts[0]


def mutation_row_attributed(row: pd.Series) -> bool:
    parsed = parse_exec_order_key(row.get("remark"))
    explicit = str(row.get("exec_order_key", "") or "")
    return bool(parsed) and (not explicit or explicit == parsed)


def broker_order_kind(row: pd.Series) -> str:
    remark = str(row.get("remark", ""))
    side = str(row.get("trd_side", row.get("side", "")) or "").split(".")[-1].upper()
    if ":exit:" in remark or side == "SELL":
        return "exit"
    if side == "BUY":
        return "entry"
    return ""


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
    return bool((pd.to_numeric(frame["ret"], errors="coerce") == 0).any())


def status_present(frame: pd.DataFrame, status: str) -> bool:
    if frame.empty or "status" not in frame.columns:
        return False
    return bool(frame["status"].fillna("").astype(str).str.contains(status, case=False, regex=False).any())


def bool_sum(frame: pd.DataFrame, column: str) -> int:
    if frame.empty or column not in frame.columns:
        return 0
    return int(frame[column].astype(bool).sum())


def first_nonempty(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, float) and math.isnan(value):
            continue
        if str(value) in {"", "nan", "NaN"}:
            continue
        return value
    return ""


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# TQQQ REAL Order Blotter",
        "",
        f"- generated_at_utc: `{report['generated_at_utc']}`",
        f"- session_date: `{report['session_date']}`",
        f"- rows: `{summary['rows']}`",
        f"- local submitted / filled / closed: `{summary['local_submitted']} / {summary['local_filled']} / {summary['local_closed']}`",
        f"- broker submit_ok / exit_submit_ok: `{summary['broker_submit_ok']} / {summary['broker_exit_submit_ok']}`",
        f"- mutation_rows: `{summary['mutation_rows']}`",
        f"- unscoped_mutation_rows: `{summary.get('unscoped_mutation_rows', 0)}`",
        f"- session_scoping_ok: `{summary.get('session_scoping_ok')}`",
        f"- unattributed_mutation_rows: `{summary['unattributed_mutation_rows']}`",
        f"- attribution_ok: `{summary['attribution_ok']}`",
        f"- mutation_keys_unique: `{summary.get('mutation_keys_unique')}`",
        "",
        "## Reconciliation Status Counts",
        "",
    ]
    for key, value in summary.get("reconciliation_status_counts", {}).items():
        lines.append(f"- {key}: `{value}`")
    if summary.get("mutation_rows_by_source"):
        lines.extend(["", "## Mutation Rows By Source", ""])
        for key, value in summary["mutation_rows_by_source"].items():
            lines.append(f"- {key}: `{value}`")
    if summary.get("unscoped_mutation_rows_by_source"):
        lines.extend(["", "## Unscoped Mutation Rows By Source", ""])
        for key, value in summary["unscoped_mutation_rows_by_source"].items():
            lines.append(f"- {key}: `{value}`")
    if summary.get("unscoped_mutation_samples"):
        lines.extend(["", "## Unscoped Mutation Samples", ""])
        for sample in summary["unscoped_mutation_samples"]:
            sample_text = ", ".join(f"{key}={value}" for key, value in sample.items() if str(value))
            lines.append(f"- {sample_text}")
    if summary.get("unattributed_mutation_samples"):
        lines.extend(["", "## Unattributed Mutation Samples", ""])
        for sample in summary["unattributed_mutation_samples"]:
            sample_text = ", ".join(f"{key}={value}" for key, value in sample.items() if str(value))
            lines.append(f"- {sample_text}")
    if summary.get("duplicate_successful_entry_submit_keys") or summary.get("duplicate_successful_exit_submit_keys"):
        lines.extend(["", "## Duplicate Successful Mutation Keys", ""])
        if summary.get("duplicate_successful_entry_submit_keys"):
            lines.append("- entry_submit: `" + ",".join(summary["duplicate_successful_entry_submit_keys"]) + "`")
        if summary.get("duplicate_successful_exit_submit_keys"):
            lines.append("- exit_submit: `" + ",".join(summary["duplicate_successful_exit_submit_keys"]) + "`")
    lines.extend(["", "## Outputs", ""])
    for key, value in report.get("outputs", {}).items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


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
