from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.build_tqqq_real_order_blotter import build_blotter


SESSION = "2026-06-29"


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_real_order_blotter_summarizes_attributed_order_lifecycle(tmp_path: Path) -> None:
    broker = tmp_path / "broker_real"
    key = "abc123"
    write_csv(tmp_path / f"paper_orders_{SESSION}.csv", [{"exec_order_key": key, "status": "submitted", "signal_index": 10, "code": "US.TQQQ"}])
    write_csv(tmp_path / f"paper_trades_{SESSION}.csv", [{"exec_order_key": key, "exit_time_utc": "2026-06-29T14:10:00Z"}])
    write_csv(broker / f"futu_real_plan_{SESSION}.csv", [{"exec_order_key": key, "session_date": SESSION, "signal_index": 10, "code": "US.TQQQ"}])
    write_csv(
        broker / f"futu_real_broker_orders_{SESSION}.csv",
        [{"remark": f"nugget_tqqq_pct0088:{key}", "trd_side": "BUY", "order_status": "FILLED_ALL"}],
    )
    mutation = [{"exec_order_key": key, "remark": f"nugget_tqqq_pct0088:{key}", "action": "place_order", "ret": 0, "session_date": SESSION}]
    write_csv(broker / f"futu_real_submit_results_{SESSION}.csv", mutation)
    write_csv(broker / f"futu_real_cancel_results_{SESSION}.csv", [], ["exec_order_key", "remark", "action", "ret", "session_date"])
    write_csv(broker / f"futu_real_exit_decisions_{SESSION}.csv", [], ["exec_order_key", "exit_reason"])
    write_csv(broker / f"futu_real_exit_submit_results_{SESSION}.csv", [], ["exec_order_key", "remark", "action", "ret", "session_date"])
    write_csv(broker / "futu_real_local_ledger.csv", mutation)
    write_csv(tmp_path / f"broker_local_reconciliation_{SESSION}.csv", [{"exec_order_key": key, "reconciliation_status": "both_entry_dealt"}])

    blotter = build_blotter(SESSION, tmp_path, broker_dir=broker)

    assert blotter["summary"]["rows"] == 1
    assert blotter["summary"]["mutation_rows"] == 2
    assert blotter["summary"]["mutation_rows_by_source"] == {"broker_ledger": 1, "broker_submit": 1}
    assert blotter["summary"]["unattributed_mutation_samples"] == []
    assert blotter["summary"]["attribution_ok"] is True
    row = blotter["rows"].iloc[0].to_dict()
    assert row["exec_order_key"] == key
    assert row["broker_submit_ret_ok"] is True
    assert row["reconciliation_status"] == "both_entry_dealt"


def test_real_order_blotter_scopes_append_only_ledger_to_session_date(tmp_path: Path) -> None:
    broker = tmp_path / "broker_real"
    key = "abc123"
    current = {"exec_order_key": key, "remark": f"nugget_tqqq_pct0088:{key}", "action": "place_order", "ret": 0, "session_date": SESSION}
    previous = {
        "exec_order_key": "old456",
        "remark": "nugget_tqqq_pct0088:old456",
        "action": "place_order",
        "ret": 0,
        "session_date": "2026-06-28",
    }
    write_csv(broker / f"futu_real_submit_results_{SESSION}.csv", [current])
    write_csv(broker / f"futu_real_cancel_results_{SESSION}.csv", [], ["exec_order_key", "remark", "action", "ret", "session_date"])
    write_csv(broker / f"futu_real_exit_submit_results_{SESSION}.csv", [], ["exec_order_key", "remark", "action", "ret", "session_date"])
    write_csv(broker / "futu_real_local_ledger.csv", [current, previous])

    blotter = build_blotter(SESSION, tmp_path, broker_dir=broker)

    assert blotter["summary"]["mutation_rows"] == 2
    assert blotter["summary"]["mutation_rows_by_source"] == {"broker_ledger": 1, "broker_submit": 1}
    assert blotter["summary"]["mutation_keys_unique"] is True


def test_real_order_blotter_reports_duplicate_successful_submit_keys(tmp_path: Path) -> None:
    broker = tmp_path / "broker_real"
    key = "abc123"
    duplicate_rows = [
        {"exec_order_key": key, "remark": f"nugget_tqqq_pct0088:{key}", "action": "place_order", "ret": 0, "session_date": SESSION},
        {"exec_order_key": key, "remark": f"nugget_tqqq_pct0088:{key}", "action": "place_order", "ret": 0, "session_date": SESSION},
    ]
    write_csv(broker / f"futu_real_submit_results_{SESSION}.csv", duplicate_rows)
    write_csv(broker / f"futu_real_cancel_results_{SESSION}.csv", [], ["exec_order_key", "remark", "action", "ret", "session_date"])
    write_csv(broker / f"futu_real_exit_submit_results_{SESSION}.csv", [], ["exec_order_key", "remark", "action", "ret", "session_date"])
    write_csv(broker / "futu_real_local_ledger.csv", duplicate_rows)

    blotter = build_blotter(SESSION, tmp_path, broker_dir=broker)

    assert blotter["summary"]["duplicate_successful_entry_submit_keys"] == [key]
    assert blotter["summary"]["duplicate_successful_exit_submit_keys"] == []
    assert blotter["summary"]["mutation_keys_unique"] is False


def test_real_order_blotter_flags_unattributed_mutation_rows(tmp_path: Path) -> None:
    broker = tmp_path / "broker_real"
    write_csv(
        broker / f"futu_real_submit_results_{SESSION}.csv",
        [{"action": "place_order", "ret": 0, "session_date": SESSION, "message": "missing remark"}],
    )
    write_csv(
        broker / "futu_real_local_ledger.csv",
        [{"action": "place_order", "ret": 0, "session_date": SESSION, "order_id": "123"}],
    )

    blotter = build_blotter(SESSION, tmp_path, broker_dir=broker)

    assert blotter["summary"]["rows"] == 0
    assert blotter["summary"]["mutation_rows"] == 2
    assert blotter["summary"]["mutation_rows_by_source"] == {"broker_ledger": 1, "broker_submit": 1}
    assert blotter["summary"]["unattributed_mutation_rows"] == 2
    assert blotter["summary"]["unattributed_mutation_samples"][0]["source"] == "broker_submit"
    assert blotter["summary"]["unattributed_mutation_samples"][0]["message"] == "missing remark"
    assert blotter["summary"]["unattributed_mutation_samples"][1]["source"] == "broker_ledger"
    assert blotter["summary"]["unattributed_mutation_samples"][1]["order_id"] == "123"
    assert blotter["summary"]["attribution_ok"] is False


def test_real_order_blotter_flags_unscoped_mutation_rows(tmp_path: Path) -> None:
    broker = tmp_path / "broker_real"
    mutation = [{"exec_order_key": "abc123", "remark": "nugget_tqqq_pct0088:abc123", "action": "place_order", "ret": 0}]
    write_csv(broker / f"futu_real_submit_results_{SESSION}.csv", mutation)
    write_csv(broker / f"futu_real_cancel_results_{SESSION}.csv", [], ["exec_order_key", "remark", "action", "ret", "session_date"])
    write_csv(broker / f"futu_real_exit_submit_results_{SESSION}.csv", [], ["exec_order_key", "remark", "action", "ret", "session_date"])
    write_csv(broker / "futu_real_local_ledger.csv", mutation)

    blotter = build_blotter(SESSION, tmp_path, broker_dir=broker)

    assert blotter["summary"]["mutation_rows"] == 2
    assert blotter["summary"]["unscoped_mutation_rows"] == 2
    assert blotter["summary"]["unscoped_mutation_rows_by_source"] == {"broker_ledger": 1, "broker_submit": 1}
    assert blotter["summary"]["unscoped_mutation_samples"][0]["source"] == "broker_submit"
    assert blotter["summary"]["session_scoping_ok"] is False
