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
DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_real_preflight"
try:
    from scripts.tqqq_live_config import broker_remark_prefix_from_env, normalize_broker_remark_prefix
except ModuleNotFoundError:  # pragma: no cover - direct script execution path.
    from tqqq_live_config import broker_remark_prefix_from_env, normalize_broker_remark_prefix  # type: ignore


ORDER_REMARK_PREFIX = broker_remark_prefix_from_env()
TRADE_CODE = "US.TQQQ"
OPEN_ORDER_STATUSES = {
    "SUBMITTING",
    "SUBMITTED",
    "WAITING_SUBMIT",
    "FILLED_PART",
}


def main() -> int:
    global ORDER_REMARK_PREFIX
    parser = argparse.ArgumentParser(description="Check one TQQQ Futu REAL read-only preflight output directory.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--expected-acc-id", type=int, default=0)
    parser.add_argument("--order-remark-prefix", default=ORDER_REMARK_PREFIX)
    args = parser.parse_args()
    ORDER_REMARK_PREFIX = normalize_broker_remark_prefix(args.order_remark_prefix)

    report = build_check(
        str(args.session_date),
        Path(args.out_dir) if args.out_dir else args.out_root / str(args.session_date),
        expected_acc_id=int(args.expected_acc_id or 0),
        order_remark_prefix=args.order_remark_prefix,
    )
    json_path = Path(report["out_dir"]) / f"real_preflight_check_{args.session_date}.json"
    md_path = Path(report["out_dir"]) / f"real_preflight_check_{args.session_date}.md"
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
    orders = read_csv(paths["orders"])
    positions = read_csv(paths["positions"])
    checks["summary_parse"] = check_bool(bool(summary), str(paths["summary"]))
    exposure = exposure_counts(orders, positions)
    counts = {
        "plan_rows": csv_rows(paths["plan"]),
        "orders_rows": int(len(orders)),
        "positions_rows": int(len(positions)),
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
        **exposure,
    }

    if summary:
        checks["real_preflight_mode"] = check_bool(
            str(summary.get("trd_env", "")).upper() == "REAL"
            and bool(summary.get("real_preflight"))
            and not bool(summary.get("real_mutation_enabled"))
            and not bool(summary.get("uses_futu_simulate_only")),
            (
                f"trd_env={summary.get('trd_env')} real_preflight={summary.get('real_preflight')} "
                f"real_mutation_enabled={summary.get('real_mutation_enabled')} "
                f"uses_futu_simulate_only={summary.get('uses_futu_simulate_only')}"
            ),
        )
        account = summary.get("account", {}) if isinstance(summary.get("account"), dict) else {}
        selected_acc_id = to_int(account.get("acc_id", 0))
        checks["real_account_selected"] = check_bool(
            selected_acc_id > 0,
            f"acc_id={account.get('acc_id', '')} security_firm={account.get('security_firm', '')}",
        )
        if expected_acc_id > 0:
            checks["real_account_matches_expected"] = check_bool(
                selected_acc_id == expected_acc_id,
                f"selected_acc_id={selected_acc_id} expected_acc_id={expected_acc_id}",
            )
        checks["accounts_seen"] = check_bool(int(summary.get("accounts_seen", 0) or 0) > 0, str(summary.get("accounts_seen", 0)))
        checks["plan_rows_match"] = check_bool(
            int(summary.get("plan_rows", 0) or 0) == counts["plan_rows"],
            f"summary={summary.get('plan_rows', 0)} file={counts['plan_rows']}",
        )
        checks["orders_rows_match"] = check_bool(
            int(summary.get("broker_orders_total", 0) or 0) == counts["orders_rows"],
            f"summary={summary.get('broker_orders_total', 0)} file={counts['orders_rows']}",
        )
        checks["submit_rows_match"] = check_bool(
            result_rows(summary, "submit_results") == counts["submit_rows"],
            f"summary={result_rows(summary, 'submit_results')} file={counts['submit_rows']}",
        )
        checks["cancel_rows_match"] = check_bool(
            result_rows(summary, "cancel_results") == counts["cancel_rows"],
            f"summary={result_rows(summary, 'cancel_results')} file={counts['cancel_rows']}",
        )
        checks["exit_submit_rows_match"] = check_bool(
            result_rows(summary, "exit_submit_results") == counts["exit_submit_rows"],
            f"summary={result_rows(summary, 'exit_submit_results')} file={counts['exit_submit_rows']}",
        )
        checks["no_mutation_results"] = check_bool(
            result_rows(summary, "submit_results") == 0
            and result_rows(summary, "cancel_results") == 0
            and result_rows(summary, "exit_submit_results") == 0
            and counts["ledger_rows"] == 0,
            (
                f"submit={result_rows(summary, 'submit_results')} cancel={result_rows(summary, 'cancel_results')} "
                f"exit_submit={result_rows(summary, 'exit_submit_results')} ledger={counts['ledger_rows']}"
            ),
        )
        checks["no_api_ret_errors"] = check_bool(
            result_ret_errors(summary, "submit_results") == 0
            and result_ret_errors(summary, "cancel_results") == 0
            and result_ret_errors(summary, "exit_submit_results") == 0
            and counts["submit_ret_error_rows"] == 0
            and counts["cancel_ret_error_rows"] == 0
            and counts["exit_submit_ret_error_rows"] == 0,
            (
                f"summary_submit={result_ret_errors(summary, 'submit_results')} "
                f"summary_cancel={result_ret_errors(summary, 'cancel_results')} "
                f"summary_exit={result_ret_errors(summary, 'exit_submit_results')} "
                f"csv_submit={counts['submit_ret_error_rows']} csv_cancel={counts['cancel_ret_error_rows']} "
                f"csv_exit={counts['exit_submit_ret_error_rows']}"
            ),
        )
    checks["positions_query_ok"] = check_bool(counts["positions_query_error_rows"] == 0, str(counts["positions_query_error_rows"]))
    checks["accinfo_query_ok"] = check_bool(counts["accinfo_query_error_rows"] == 0, str(counts["accinfo_query_error_rows"]))
    checks["no_tqqq_position"] = check_bool(
        float(counts["tqqq_position_qty"]) <= 0.0,
        f"qty={counts['tqqq_position_qty']} rows={counts['tqqq_position_rows']}",
    )
    checks["no_tqqq_open_orders"] = check_bool(
        int(counts["tqqq_open_order_rows"]) == 0,
        (
            f"total={counts['tqqq_open_order_rows']} "
            f"strategy={counts['strategy_open_order_rows']} "
            f"non_strategy={counts['non_strategy_tqqq_open_order_rows']}"
        ),
    )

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


def to_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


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
    except Exception:
        return pd.DataFrame()


def csv_rows(path: Path) -> int:
    return int(len(read_csv(path)))


def csv_ret_errors(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    frame = read_csv(path)
    if frame.empty:
        return 0
    if "ret" not in frame.columns:
        return 0
    ret = pd.to_numeric(frame["ret"], errors="coerce")
    return int(((ret.notna()) & (ret != 0)).sum())


def csv_query_errors(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    frame = read_csv(path)
    if frame.empty:
        return 0
    if "query_error" not in frame.columns:
        return 0
    return int(frame["query_error"].fillna("").astype(str).str.len().gt(0).sum())


def exposure_counts(orders: pd.DataFrame, positions: pd.DataFrame) -> dict[str, int | float]:
    tqqq_positions = filter_code(positions, TRADE_CODE)
    position_qty = position_quantity(tqqq_positions)
    tqqq_open_orders = open_orders(filter_code(orders, TRADE_CODE))
    strategy_open = strategy_orders(tqqq_open_orders)
    return {
        "tqqq_position_rows": int(len(tqqq_positions)),
        "tqqq_position_qty": float(round(position_qty, 6)),
        "tqqq_open_order_rows": int(len(tqqq_open_orders)),
        "strategy_open_order_rows": int(len(strategy_open)),
        "non_strategy_tqqq_open_order_rows": int(max(0, len(tqqq_open_orders) - len(strategy_open))),
    }


def filter_code(frame: pd.DataFrame, code: str) -> pd.DataFrame:
    if frame.empty or "query_error" in frame.columns:
        return frame.head(0).copy()
    if "code" not in frame.columns:
        return frame.head(0).copy()
    return frame[frame["code"].fillna("").astype(str).eq(code)].copy()


def position_quantity(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    total = 0.0
    for row in frame.to_dict("records"):
        total += max(0.0, numeric_first(row, ["qty", "quantity", "can_sell_qty", "sellable_qty", "position_qty"]))
    return total


def open_orders(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.head(0).copy()
    status_column = "order_status" if "order_status" in frame.columns else "status" if "status" in frame.columns else ""
    if not status_column:
        return frame.copy()
    status = frame[status_column].map(normalized_text)
    return frame[status.isin(OPEN_ORDER_STATUSES)].copy()


def strategy_orders(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "remark" not in frame.columns:
        return frame.head(0).copy()
    return frame[frame["remark"].fillna("").astype(str).str.startswith(f"{ORDER_REMARK_PREFIX}:")].copy()


def normalized_text(value: Any) -> str:
    return str(value or "").split(".")[-1].upper()


def numeric_first(row: dict[str, Any], keys: list[str]) -> float:
    for key in keys:
        if key not in row:
            continue
        try:
            value = float(row.get(key) or 0.0)
        except (TypeError, ValueError):
            continue
        if pd.notna(value):
            return value
    return 0.0


def result_rows(summary: dict[str, Any], key: str) -> int:
    value = summary.get(key, {})
    return int(value.get("rows", 0) or 0) if isinstance(value, dict) else 0


def result_ret_errors(summary: dict[str, Any], key: str) -> int:
    value = summary.get(key, {})
    return int(value.get("ret_error", 0) or 0) if isinstance(value, dict) else 0


def summary_subset(summary: dict[str, Any]) -> dict[str, Any]:
    if not summary:
        return {}
    keys = [
        "mode",
        "trd_env",
        "real_preflight",
        "real_mutation_enabled",
        "uses_futu_simulate_only",
        "accounts_seen",
        "plan_rows",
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
        "# TQQQ REAL Preflight Check",
        "",
        f"- generated_at_utc: `{report['generated_at_utc']}`",
        f"- session_date: `{report['session_date']}`",
        f"- passed: `{report['passed']}`",
        f"- out_dir: `{report['out_dir']}`",
        "",
        "## Checks",
        "",
    ]
    for key, value in report["checks"].items():
        mark = "PASS" if value["pass"] else "FAIL"
        lines.append(f"- {mark} `{key}`: {value['detail']}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
