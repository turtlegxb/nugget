from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.check_tqqq_futu_broker_health_outputs import build_check


SESSION = "2026-06-29"


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def make_health_fixture(
    out_dir: Path,
    *,
    broker_prefix: str = "futu_real",
    strategy_open_order: bool = False,
    non_strategy_open_order: bool = False,
    tqqq_position_qty: int = 0,
    submit_ret: int | None = None,
    accinfo_query_error: str = "",
) -> None:
    submit_rows = []
    submit_ret_error = 0
    if submit_ret is not None:
        submit_rows = [{"action": "place_order", "ret": submit_ret, "message": "synthetic"}]
        submit_ret_error = 0 if submit_ret == 0 else 1
    order_rows = []
    if strategy_open_order:
        order_rows.append(
            {
                "code": "US.TQQQ",
                "order_status": "SUBMITTED",
                "remark": "nugget_tqqq_pct0088:entry:abc",
                "qty": 10,
            }
        )
    if non_strategy_open_order:
        order_rows.append({"code": "US.TQQQ", "order_status": "SUBMITTED", "remark": "manual", "qty": 5})
    position_rows = []
    if tqqq_position_qty:
        position_rows.append({"code": "US.TQQQ", "qty": tqqq_position_qty, "can_sell_qty": tqqq_position_qty})
    broker_orders_total = len(order_rows)
    summary = {
        "mode": "real_preflight+dry_run_sync" if broker_prefix == "futu_real" else "dry_run_sync",
        "trd_env": "REAL" if broker_prefix == "futu_real" else "SIMULATE",
        "real_preflight": broker_prefix == "futu_real",
        "real_mutation_enabled": False,
        "uses_futu_simulate_only": broker_prefix == "futu_sim",
        "account": {"acc_id": 12345, "security_firm": "FUTUSECURITIES"},
        "accounts_seen": 1,
        "plan_rows": 0,
        "broker_orders_total": broker_orders_total,
        "broker_strategy_orders": 1 if strategy_open_order else 0,
        "submit_results": {"rows": len(submit_rows), "ret_ok": 1 if submit_ret == 0 else 0, "ret_error": submit_ret_error},
        "cancel_results": {"rows": 0, "ret_ok": 0, "ret_error": 0},
        "exit_submit_results": {"rows": 0, "ret_ok": 0, "ret_error": 0},
    }
    write_json(out_dir / f"{broker_prefix}_summary_{SESSION}.json", summary)
    (out_dir / f"{broker_prefix}_report_{SESSION}.md").write_text("# broker health\n", encoding="utf-8")
    write_csv(out_dir / f"{broker_prefix}_plan_{SESSION}.csv", [], ["remark"])
    write_csv(out_dir / f"{broker_prefix}_broker_orders_{SESSION}.csv", order_rows, ["code", "order_status", "remark", "qty"])
    write_csv(out_dir / f"{broker_prefix}_positions_{SESSION}.csv", position_rows, ["code", "qty", "can_sell_qty"])
    accinfo_rows = [{"cash": 20000.0}]
    if accinfo_query_error:
        accinfo_rows = [{"cash": "", "query_error": accinfo_query_error}]
    write_csv(out_dir / f"{broker_prefix}_accinfo_{SESSION}.csv", accinfo_rows)
    write_csv(out_dir / f"{broker_prefix}_submit_results_{SESSION}.csv", submit_rows, ["action", "ret", "message"])
    write_csv(out_dir / f"{broker_prefix}_cancel_results_{SESSION}.csv", [], ["action", "ret", "message"])
    write_csv(out_dir / f"{broker_prefix}_exit_decisions_{SESSION}.csv", [], ["action"])
    write_csv(out_dir / f"{broker_prefix}_exit_submit_results_{SESSION}.csv", [], ["action", "ret", "message"])
    write_csv(out_dir / f"{broker_prefix}_local_ledger.csv", submit_rows, ["action", "ret", "message"])


def test_broker_health_allows_strategy_exposure_snapshot(tmp_path: Path) -> None:
    make_health_fixture(tmp_path, strategy_open_order=True, tqqq_position_qty=10)

    report = build_check(SESSION, tmp_path, "futu_real")

    assert report["passed"] is True
    assert report["counts"]["tqqq_position_qty"] == 10
    assert report["checks"]["no_non_strategy_tqqq_open_orders"] == {
        "pass": True,
        "detail": "total=1 strategy=1 non_strategy=0",
    }


def test_broker_health_require_flat_rejects_strategy_exposure_snapshot(tmp_path: Path) -> None:
    make_health_fixture(tmp_path, strategy_open_order=True, tqqq_position_qty=10)

    report = build_check(SESSION, tmp_path, "futu_real", require_flat=True)

    assert report["passed"] is False
    assert report["require_flat"] is True
    assert report["checks"]["no_tqqq_position_when_flat_required"] == {
        "pass": False,
        "detail": "qty=10.0 rows=1",
    }
    assert report["checks"]["no_tqqq_open_orders_when_flat_required"] == {
        "pass": False,
        "detail": "total=1 strategy=1 non_strategy=0",
    }


def test_broker_health_require_flat_passes_when_account_is_flat(tmp_path: Path) -> None:
    make_health_fixture(tmp_path)

    report = build_check(SESSION, tmp_path, "futu_real", require_flat=True, expected_acc_id=12345)

    assert report["passed"] is True
    assert report["expected_acc_id"] == 12345
    assert report["checks"]["account_matches_expected"] == {
        "pass": True,
        "detail": "selected_acc_id=12345 expected_acc_id=12345",
    }
    assert report["checks"]["no_tqqq_position_when_flat_required"] == {
        "pass": True,
        "detail": "qty=0.0 rows=0",
    }
    assert report["checks"]["no_tqqq_open_orders_when_flat_required"] == {
        "pass": True,
        "detail": "total=0 strategy=0 non_strategy=0",
    }


def test_broker_health_validates_expected_account_id(tmp_path: Path) -> None:
    make_health_fixture(tmp_path)

    report = build_check(SESSION, tmp_path, "futu_real", expected_acc_id=67890)

    assert report["passed"] is False
    assert report["checks"]["account_matches_expected"] == {
        "pass": False,
        "detail": "selected_acc_id=12345 expected_acc_id=67890",
    }


def test_broker_health_fails_on_non_strategy_tqqq_open_order(tmp_path: Path) -> None:
    make_health_fixture(tmp_path, non_strategy_open_order=True)

    report = build_check(SESSION, tmp_path, "futu_real")

    assert report["passed"] is False
    assert report["checks"]["no_non_strategy_tqqq_open_orders"] == {
        "pass": False,
        "detail": "total=1 strategy=0 non_strategy=1",
    }


def test_broker_health_fails_on_mutation_rows(tmp_path: Path) -> None:
    make_health_fixture(tmp_path, submit_ret=0)

    report = build_check(SESSION, tmp_path, "futu_real")

    assert report["passed"] is False
    assert report["checks"]["no_mutation_results"] == {
        "pass": False,
        "detail": "submit=1 cancel=0 exit_submit=0 ledger=1",
    }


def test_broker_health_fails_on_account_query_error(tmp_path: Path) -> None:
    make_health_fixture(tmp_path, accinfo_query_error="synthetic account query failure")

    report = build_check(SESSION, tmp_path, "futu_real")

    assert report["passed"] is False
    assert report["checks"]["accinfo_query_ok"] == {"pass": False, "detail": "1"}


def test_broker_health_supports_sim_snapshot(tmp_path: Path) -> None:
    make_health_fixture(tmp_path, broker_prefix="futu_sim")

    report = build_check(SESSION, tmp_path, "futu_sim")

    assert report["passed"] is True
    assert report["checks"]["broker_env_mode"] == {
        "pass": True,
        "detail": "trd_env=SIMULATE uses_futu_simulate_only=True",
    }
