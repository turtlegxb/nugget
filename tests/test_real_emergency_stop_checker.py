from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.check_tqqq_futu_real_emergency_stop_outputs import build_check


SESSION = "2026-06-29"


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def make_emergency_fixture(
    out_dir: Path,
    *,
    open_strategy_order: bool = False,
    cancel_ret: int = 0,
    cancel_session_date: str = SESSION,
    cancel_remark: str = "nugget_tqqq_pct0088:test",
    cancel_exec_order_key: str = "test",
) -> None:
    cancel_rows = [
        {
            "action": "cancel_order",
            "ret": cancel_ret,
            "message": "" if cancel_ret == 0 else "synthetic",
            "session_date": cancel_session_date,
            "remark": cancel_remark,
            "exec_order_key": cancel_exec_order_key,
        }
    ]
    summary = {
        "mode": "real_mutation+cancel_open",
        "trd_env": "REAL",
        "real_preflight": False,
        "real_mutation_enabled": True,
        "uses_futu_simulate_only": False,
        "account": {"acc_id": 12345, "security_firm": "FUTUSECURITIES"},
        "broker_orders_total": 1,
        "broker_strategy_orders": 1,
        "submit_results": {"rows": 0, "ret_ok": 0, "ret_error": 0},
        "cancel_results": {"rows": 1, "ret_ok": 1 if cancel_ret == 0 else 0, "ret_error": 0 if cancel_ret == 0 else 1},
        "exit_submit_results": {"rows": 0, "ret_ok": 0, "ret_error": 0},
    }
    write_json(out_dir / f"futu_real_summary_{SESSION}.json", summary)
    (out_dir / f"futu_real_report_{SESSION}.md").write_text("# emergency\n", encoding="utf-8")
    write_csv(out_dir / f"futu_real_plan_{SESSION}.csv", [], ["remark"])
    status = "SUBMITTED" if open_strategy_order else "CANCELLED_ALL"
    write_csv(
        out_dir / f"futu_real_broker_orders_{SESSION}.csv",
        [{"remark": "nugget_tqqq_pct0088:test", "order_status": status, "trd_side": "BUY"}],
    )
    write_csv(out_dir / f"futu_real_positions_{SESSION}.csv", [{"code": "US.TQQQ"}])
    write_csv(out_dir / f"futu_real_accinfo_{SESSION}.csv", [{"cash": 20000.0}])
    write_csv(out_dir / f"futu_real_submit_results_{SESSION}.csv", [], ["action", "ret", "message"])
    write_csv(
        out_dir / f"futu_real_cancel_results_{SESSION}.csv",
        cancel_rows,
        ["action", "ret", "message", "session_date", "remark", "exec_order_key"],
    )
    write_csv(out_dir / f"futu_real_exit_decisions_{SESSION}.csv", [], ["action"])
    write_csv(out_dir / f"futu_real_exit_submit_results_{SESSION}.csv", [], ["action", "ret", "message"])
    write_csv(
        out_dir / "futu_real_local_ledger.csv",
        cancel_rows,
        ["action", "ret", "message", "session_date", "remark", "exec_order_key"],
    )


def test_real_emergency_stop_checker_passes_after_strategy_orders_are_not_open(tmp_path: Path) -> None:
    make_emergency_fixture(tmp_path)

    report = build_check(SESSION, tmp_path, expected_acc_id=12345)

    assert report["passed"] is True
    assert report["expected_acc_id"] == 12345
    assert report["checks"]["real_emergency_cancel_mode"]["pass"] is True
    assert report["checks"]["real_account_matches_expected"] == {
        "pass": True,
        "detail": "selected_acc_id=12345 expected_acc_id=12345",
    }
    assert report["checks"]["no_open_strategy_orders_after_cancel"] == {"pass": True, "detail": "0"}
    assert report["checks"]["cancel_records_session_scoped"] == {"pass": True, "detail": "0"}
    assert report["checks"]["ledger_cancel_mutations_session_scoped"] == {"pass": True, "detail": "0"}
    assert report["checks"]["cancel_records_attributed"] == {"pass": True, "detail": "0"}
    assert report["checks"]["ledger_cancel_mutations_attributed"] == {"pass": True, "detail": "0"}


def test_real_emergency_stop_checker_validates_expected_account_id(tmp_path: Path) -> None:
    make_emergency_fixture(tmp_path)

    report = build_check(SESSION, tmp_path, expected_acc_id=67890)

    assert report["passed"] is False
    assert report["checks"]["real_account_matches_expected"] == {
        "pass": False,
        "detail": "selected_acc_id=12345 expected_acc_id=67890",
    }


def test_real_emergency_stop_checker_fails_when_strategy_order_remains_open(tmp_path: Path) -> None:
    make_emergency_fixture(tmp_path, open_strategy_order=True)

    report = build_check(SESSION, tmp_path)

    assert report["passed"] is False
    assert report["checks"]["no_open_strategy_orders_after_cancel"] == {"pass": False, "detail": "1"}


def test_real_emergency_stop_checker_fails_on_cancel_ret_error(tmp_path: Path) -> None:
    make_emergency_fixture(tmp_path, cancel_ret=-1)

    report = build_check(SESSION, tmp_path)

    assert report["passed"] is False
    assert report["checks"]["cancel_no_ret_errors"] == {"pass": False, "detail": "summary=1 file=1"}


def test_real_emergency_stop_checker_requires_session_scoped_cancel_records(tmp_path: Path) -> None:
    make_emergency_fixture(tmp_path, cancel_session_date="2026-06-28")

    report = build_check(SESSION, tmp_path)

    assert report["passed"] is False
    assert report["checks"]["cancel_records_session_scoped"] == {"pass": False, "detail": "1"}
    assert report["checks"]["ledger_cancel_mutations_session_scoped"] == {"pass": False, "detail": "1"}
    assert report["checks"]["ledger_covers_cancel_mutations"]["pass"] is True


def test_real_emergency_stop_checker_requires_attributed_cancel_records(tmp_path: Path) -> None:
    make_emergency_fixture(tmp_path, cancel_remark="manual_cancel", cancel_exec_order_key="")

    report = build_check(SESSION, tmp_path)

    assert report["passed"] is False
    assert report["checks"]["cancel_records_attributed"] == {"pass": False, "detail": "1"}
    assert report["checks"]["ledger_cancel_mutations_attributed"] == {"pass": False, "detail": "1"}
