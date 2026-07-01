from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
NY_TZ = ZoneInfo("America/New_York")
DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_real_emergency_stop"
try:
    from scripts.tqqq_live_config import broker_remark_prefix_from_env, normalize_broker_remark_prefix
except ModuleNotFoundError:  # pragma: no cover - direct script execution path.
    from tqqq_live_config import broker_remark_prefix_from_env, normalize_broker_remark_prefix  # type: ignore


ORDER_REMARK_PREFIX = broker_remark_prefix_from_env()
OPEN_ORDER_STATUSES = {
    "SUBMITTING",
    "SUBMITTED",
    "WAITING_SUBMIT",
    "FILLED_PART",
}
CANCEL_MUTATION_ACTIONS = {"cancel_order"}


def main() -> int:
    global ORDER_REMARK_PREFIX
    parser = argparse.ArgumentParser(description="Check one TQQQ REAL emergency stop/cancel output directory.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--expected-acc-id", type=int, default=0)
    parser.add_argument("--order-remark-prefix", default=ORDER_REMARK_PREFIX)
    args = parser.parse_args()
    ORDER_REMARK_PREFIX = normalize_broker_remark_prefix(args.order_remark_prefix)

    out_dir = Path(args.out_dir) if args.out_dir else args.out_root / str(args.session_date)
    report = build_check(
        str(args.session_date),
        out_dir,
        expected_acc_id=int(args.expected_acc_id or 0),
        order_remark_prefix=args.order_remark_prefix,
    )
    json_path = out_dir / f"real_emergency_stop_check_{args.session_date}.json"
    md_path = out_dir / f"real_emergency_stop_check_{args.session_date}.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def build_check(
    session_date: str,
    out_dir: Path,
    *,
    expected_acc_id: int = 0,
    order_remark_prefix: str | None = None,
) -> dict[str, Any]:
    global ORDER_REMARK_PREFIX
    ORDER_REMARK_PREFIX = normalize_broker_remark_prefix(order_remark_prefix or broker_remark_prefix_from_env())
    paths = {
        "summary": out_dir / f"futu_real_summary_{session_date}.json",
        "report": out_dir / f"futu_real_report_{session_date}.md",
        "plan": out_dir / f"futu_real_plan_{session_date}.csv",
        "orders": out_dir / f"futu_real_broker_orders_{session_date}.csv",
        "positions": out_dir / f"futu_real_positions_{session_date}.csv",
        "accinfo": out_dir / f"futu_real_accinfo_{session_date}.csv",
        "submit": out_dir / f"futu_real_submit_results_{session_date}.csv",
        "cancel": out_dir / f"futu_real_cancel_results_{session_date}.csv",
        "exit_decisions": out_dir / f"futu_real_exit_decisions_{session_date}.csv",
        "exit_submit": out_dir / f"futu_real_exit_submit_results_{session_date}.csv",
        "ledger": out_dir / "futu_real_local_ledger.csv",
    }
    checks: dict[str, dict[str, Any]] = {}
    checks["out_dir_exists"] = check_bool(out_dir.exists(), str(out_dir))
    for key, path in paths.items():
        checks[f"{key}_exists"] = check_bool(path.exists(), str(path))

    summary = read_json(paths["summary"])
    checks["summary_parse"] = check_bool(bool(summary), str(paths["summary"]))
    orders = read_csv(paths["orders"])
    open_strategy_rows = count_open_strategy_orders(orders)
    counts = {
        "plan_rows": csv_rows(paths["plan"]),
        "orders_rows": len(orders),
        "open_strategy_order_rows": open_strategy_rows,
        "positions_rows": csv_rows(paths["positions"]),
        "accinfo_rows": csv_rows(paths["accinfo"]),
        "submit_rows": csv_rows(paths["submit"]),
        "cancel_rows": csv_rows(paths["cancel"]),
        "exit_decision_rows": csv_rows(paths["exit_decisions"]),
        "exit_submit_rows": csv_rows(paths["exit_submit"]),
        "ledger_rows": csv_rows(paths["ledger"]),
        "submit_ret_error_rows": csv_ret_errors(paths["submit"]),
        "cancel_ret_error_rows": csv_ret_errors(paths["cancel"]),
        "exit_submit_ret_error_rows": csv_ret_errors(paths["exit_submit"]),
        "positions_query_error_rows": csv_query_errors(paths["positions"]),
        "accinfo_query_error_rows": csv_query_errors(paths["accinfo"]),
        "cancel_mutation_rows": mutation_row_count(paths["cancel"], session_date=session_date),
        "ledger_cancel_mutation_rows": mutation_row_count(paths["ledger"], session_date=session_date),
        "cancel_mutation_session_mismatch_rows": mutation_session_mismatch_rows(paths["cancel"], session_date=session_date),
        "ledger_cancel_mutation_session_mismatch_rows": mutation_session_mismatch_rows(
            paths["ledger"],
            session_date=session_date,
        ),
        "cancel_mutation_unattributed_rows": mutation_unattributed_rows(paths["cancel"], session_date=session_date),
        "ledger_cancel_mutation_unattributed_rows": mutation_unattributed_rows(paths["ledger"], session_date=session_date),
    }

    if summary:
        checks["real_emergency_cancel_mode"] = check_bool(
            str(summary.get("trd_env", "")).upper() == "REAL"
            and "cancel_open" in str(summary.get("mode", ""))
            and not bool(summary.get("real_preflight"))
            and bool(summary.get("real_mutation_enabled"))
            and not bool(summary.get("uses_futu_simulate_only")),
            (
                f"mode={summary.get('mode')} trd_env={summary.get('trd_env')} "
                f"real_preflight={summary.get('real_preflight')} "
                f"real_mutation_enabled={summary.get('real_mutation_enabled')} "
                f"uses_futu_simulate_only={summary.get('uses_futu_simulate_only')}"
            ),
        )
        checks["real_account_selected"] = check_bool(
            account_id(summary) > 0,
            f"acc_id={account_id(summary)}",
        )
        if expected_acc_id > 0:
            checks["real_account_matches_expected"] = check_bool(
                account_id(summary) == expected_acc_id,
                f"selected_acc_id={account_id(summary)} expected_acc_id={expected_acc_id}",
            )
        checks["cancel_rows_match"] = check_bool(
            result_rows(summary, "cancel_results") == counts["cancel_rows"],
            f"summary={result_rows(summary, 'cancel_results')} file={counts['cancel_rows']}",
        )
        checks["submit_rows_zero"] = check_bool(
            result_rows(summary, "submit_results") == 0 and counts["submit_rows"] == 0,
            f"summary={result_rows(summary, 'submit_results')} file={counts['submit_rows']}",
        )
        checks["exit_submit_rows_zero"] = check_bool(
            result_rows(summary, "exit_submit_results") == 0 and counts["exit_submit_rows"] == 0,
            f"summary={result_rows(summary, 'exit_submit_results')} file={counts['exit_submit_rows']}",
        )
        checks["cancel_no_ret_errors"] = check_bool(
            result_ret_errors(summary, "cancel_results") == 0 and counts["cancel_ret_error_rows"] == 0,
            f"summary={result_ret_errors(summary, 'cancel_results')} file={counts['cancel_ret_error_rows']}",
        )
        checks["ledger_covers_cancel_mutations"] = check_bool(
            counts["ledger_cancel_mutation_rows"] >= counts["cancel_mutation_rows"],
            (
                f"ledger_session_cancel_mutations={counts['ledger_cancel_mutation_rows']} "
                f"cancel_session_mutations={counts['cancel_mutation_rows']}"
            ),
        )
        checks["cancel_records_session_scoped"] = check_bool(
            counts["cancel_mutation_session_mismatch_rows"] == 0,
            str(counts["cancel_mutation_session_mismatch_rows"]),
        )
        checks["ledger_cancel_mutations_session_scoped"] = check_bool(
            counts["ledger_cancel_mutation_session_mismatch_rows"] == 0,
            str(counts["ledger_cancel_mutation_session_mismatch_rows"]),
        )
        checks["cancel_records_attributed"] = check_bool(
            counts["cancel_mutation_unattributed_rows"] == 0,
            str(counts["cancel_mutation_unattributed_rows"]),
        )
        checks["ledger_cancel_mutations_attributed"] = check_bool(
            counts["ledger_cancel_mutation_unattributed_rows"] == 0,
            str(counts["ledger_cancel_mutation_unattributed_rows"]),
        )
    checks["no_open_strategy_orders_after_cancel"] = check_bool(
        counts["open_strategy_order_rows"] == 0,
        str(counts["open_strategy_order_rows"]),
    )
    checks["positions_query_ok"] = check_bool(counts["positions_query_error_rows"] == 0, str(counts["positions_query_error_rows"]))
    checks["accinfo_query_ok"] = check_bool(counts["accinfo_query_error_rows"] == 0, str(counts["accinfo_query_error_rows"]))
    checks["submit_no_ret_errors"] = check_bool(counts["submit_ret_error_rows"] == 0, str(counts["submit_ret_error_rows"]))
    checks["exit_submit_no_ret_errors"] = check_bool(counts["exit_submit_ret_error_rows"] == 0, str(counts["exit_submit_ret_error_rows"]))

    passed = all(bool(item["pass"]) for item in checks.values())
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "out_dir": str(out_dir),
        "order_remark_prefix": ORDER_REMARK_PREFIX,
        "expected_acc_id": int(expected_acc_id or 0),
        "passed": passed,
        "counts": counts,
        "summary": summary_subset(summary),
        "checks": checks,
    }


def check_bool(value: bool, detail: str) -> dict[str, Any]:
    return {"pass": bool(value), "detail": detail}


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def csv_rows(path: Path) -> int:
    return int(len(read_csv(path)))


def csv_ret_errors(path: Path) -> int:
    frame = read_csv(path)
    if frame.empty or "ret" not in frame.columns:
        return 0
    ret = pd.to_numeric(frame["ret"], errors="coerce")
    return int(((ret.notna()) & (ret != 0)).sum())


def csv_query_errors(path: Path) -> int:
    frame = read_csv(path)
    if frame.empty or "query_error" not in frame.columns:
        return 0
    return int(frame["query_error"].fillna("").astype(str).str.len().gt(0).sum())


def mutation_rows(path: Path, *, session_date: str | None = None) -> pd.DataFrame:
    frame = read_csv(path)
    if frame.empty or "action" not in frame.columns:
        return pd.DataFrame()
    actions = frame["action"].fillna("").astype(str)
    out = frame[actions.isin(CANCEL_MUTATION_ACTIONS)].copy()
    if out.empty:
        return out
    if session_date is not None and "session_date" in out.columns:
        out = out[out["session_date"].fillna("").astype(str) == str(session_date)].copy()
    return out


def mutation_row_count(path: Path, *, session_date: str) -> int:
    return int(len(mutation_rows(path, session_date=session_date)))


def mutation_session_mismatch_rows(path: Path, *, session_date: str) -> int:
    rows = mutation_rows(path)
    if rows.empty:
        return 0
    if "session_date" not in rows.columns:
        return int(len(rows))
    return int(rows["session_date"].fillna("").astype(str).ne(str(session_date)).sum())


def mutation_unattributed_rows(path: Path, *, session_date: str) -> int:
    rows = mutation_rows(path, session_date=session_date)
    if rows.empty:
        return 0
    if "remark" not in rows.columns:
        return int(len(rows))
    remark = rows["remark"].fillna("").astype(str)
    if "exec_order_key" in rows.columns:
        exec_key = rows["exec_order_key"].fillna("").astype(str)
        parsed = remark.map(remark_exec_key)
        return int((~remark.str.startswith(f"{ORDER_REMARK_PREFIX}:") | parsed.eq("") | (exec_key.ne("") & exec_key.ne(parsed))).sum())
    return int((~remark.str.startswith(f"{ORDER_REMARK_PREFIX}:") | remark.map(remark_exec_key).eq("")).sum())


def count_open_strategy_orders(orders: pd.DataFrame) -> int:
    if orders.empty or "remark" not in orders.columns:
        return 0
    strategy = orders[orders["remark"].fillna("").astype(str).str.startswith(f"{ORDER_REMARK_PREFIX}:")].copy()
    if strategy.empty:
        return 0
    status_column = "order_status" if "order_status" in strategy.columns else "status" if "status" in strategy.columns else ""
    if not status_column:
        return int(len(strategy))
    status = strategy[status_column].map(normalized_text)
    return int(status.isin(OPEN_ORDER_STATUSES).sum())


def normalized_text(value: Any) -> str:
    return str(value or "").split(".")[-1].upper()


def result_rows(summary: dict[str, Any], key: str) -> int:
    value = summary.get(key, {})
    return int(value.get("rows", 0) or 0) if isinstance(value, dict) else 0


def result_ret_errors(summary: dict[str, Any], key: str) -> int:
    value = summary.get(key, {})
    return int(value.get("ret_error", 0) or 0) if isinstance(value, dict) else 0


def remark_exec_key(value: Any) -> str:
    remark = str(value or "")
    prefix = f"{ORDER_REMARK_PREFIX}:"
    if not remark.startswith(prefix):
        return ""
    rest = remark[len(prefix) :]
    return rest.split(":", 1)[0]


def account_id(summary: dict[str, Any]) -> int:
    account = summary.get("account", {}) if isinstance(summary.get("account"), dict) else {}
    try:
        return int(account.get("acc_id", 0) or 0)
    except (TypeError, ValueError):
        return 0


def summary_subset(summary: dict[str, Any]) -> dict[str, Any]:
    if not summary:
        return {}
    keys = [
        "mode",
        "trd_env",
        "real_preflight",
        "real_mutation_enabled",
        "uses_futu_simulate_only",
        "broker_orders_total",
        "broker_strategy_orders",
        "submit_results",
        "cancel_results",
        "exit_submit_results",
    ]
    out = {key: summary.get(key) for key in keys if key in summary}
    if isinstance(summary.get("account"), dict):
        out["account"] = summary["account"]
    return out


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# TQQQ REAL Emergency Stop Check",
        "",
        f"- generated_at_utc: `{report['generated_at_utc']}`",
        f"- session_date: `{report['session_date']}`",
        f"- passed: `{report['passed']}`",
        f"- out_dir: `{report['out_dir']}`",
        "",
        "## Counts",
        "",
    ]
    for key, value in report["counts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Checks", ""])
    for key, value in report["checks"].items():
        mark = "PASS" if value["pass"] else "FAIL"
        lines.append(f"- {mark} `{key}`: {value['detail']}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
