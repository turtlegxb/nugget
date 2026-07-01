from __future__ import annotations

from pathlib import Path

import pandas as pd

import scripts.reconcile_tqqq_broker_vs_local_paper as reconciliation


SESSION = "2026-06-29"
ORDER_REMARK_PREFIX = "nugget_tqqq_pct0088"


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def test_parse_broker_exec_key_requires_current_strategy_prefix() -> None:
    previous_prefix = reconciliation.ORDER_REMARK_PREFIX
    reconciliation.ORDER_REMARK_PREFIX = f"{ORDER_REMARK_PREFIX}:"
    try:
        assert reconciliation.parse_broker_exec_key(f"{ORDER_REMARK_PREFIX}:abc123") == "abc123"
        assert reconciliation.parse_broker_exec_key(f"{ORDER_REMARK_PREFIX}:exit:abc123:target") == "abc123"
        assert reconciliation.parse_broker_exec_key("manual:abc123") == ""
        assert reconciliation.parse_broker_exec_key("nugget_tqqq_q050:abc123") == ""
    finally:
        reconciliation.ORDER_REMARK_PREFIX = previous_prefix


def test_reconciliation_ignores_broker_orders_without_current_strategy_prefix(tmp_path: Path) -> None:
    broker = tmp_path / "broker_sim"
    write_csv(
        broker / f"futu_sim_broker_orders_{SESSION}.csv",
        [
            {
                "remark": "manual:abc123",
                "trd_side": "BUY",
                "order_status": "FILLED_ALL",
                "dealt_qty": 100,
                "dealt_avg_price": 42.0,
            }
        ],
    )

    report = reconciliation.reconcile(
        SESSION,
        tmp_path,
        broker,
        "futu_sim",
        order_remark_prefix=ORDER_REMARK_PREFIX,
    )

    assert report["order_remark_prefix"] == ORDER_REMARK_PREFIX
    assert report["summary"]["rows"] == 0
    assert report["summary"]["broker_entry_dealt"] == 0
    assert report["rows"].empty


def test_reconciliation_matches_prefixed_entry_and_exit_broker_orders(tmp_path: Path) -> None:
    broker = tmp_path / "broker_real"
    key = "abc123"
    write_csv(
        tmp_path / f"paper_orders_{SESSION}.csv",
        [
            {
                "exec_order_key": key,
                "session_date": SESSION,
                "signal_index": 10,
                "code": "US.TQQQ",
                "status": "filled",
                "event_time_utc": "2026-06-29T13:31:00Z",
                "qty": 100,
                "fill_price": 42.0,
            }
        ],
    )
    write_csv(
        tmp_path / f"paper_trades_{SESSION}.csv",
        [
            {
                "exec_order_key": key,
                "session_date": SESSION,
                "exit_time_utc": "2026-06-29T15:30:00Z",
                "exit_reason": "target",
                "exit_price": 42.5,
                "net_pnl": 47.0,
            }
        ],
    )
    write_csv(
        broker / f"futu_real_plan_{SESSION}.csv",
        [{"exec_order_key": key, "session_date": SESSION, "signal_index": 10, "code": "US.TQQQ", "qty": 100, "price": 42.0}],
    )
    write_csv(
        broker / f"futu_real_broker_orders_{SESSION}.csv",
        [
            {
                "remark": f"{ORDER_REMARK_PREFIX}:{key}",
                "trd_side": "BUY",
                "order_status": "FILLED_ALL",
                "dealt_qty": 100,
                "dealt_avg_price": 42.0,
            },
            {
                "remark": f"{ORDER_REMARK_PREFIX}:exit:{key}:target",
                "trd_side": "SELL",
                "order_status": "FILLED_ALL",
                "dealt_qty": 100,
                "dealt_avg_price": 42.5,
            },
            {
                "remark": "manual:abc123",
                "trd_side": "BUY",
                "order_status": "FILLED_ALL",
                "dealt_qty": 100,
                "dealt_avg_price": 42.1,
            },
        ],
    )

    report = reconciliation.reconcile(
        SESSION,
        tmp_path,
        broker,
        "futu_real",
        order_remark_prefix=ORDER_REMARK_PREFIX,
    )

    assert report["summary"]["rows"] == 1
    assert report["summary"]["broker_entry_dealt"] == 1
    assert report["summary"]["broker_exit_dealt"] == 1
    row = report["rows"].iloc[0].to_dict()
    assert row["exec_order_key"] == key
    assert row["broker_entry_order_count"] == 1
    assert row["broker_exit_order_count"] == 1
    assert row["broker_entry_dealt_avg_price"] == 42.0
    assert row["broker_exit_dealt_avg_price"] == 42.5
    assert row["reconciliation_status"] == "both_closed_or_exit_dealt"
