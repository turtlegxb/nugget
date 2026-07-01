from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.check_tqqq_daily_futu_sim_outputs import build_check
from scripts.check_tqqq_futu_real_preflight_outputs import build_check as build_preflight_check


SESSION = "2026-06-29"


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def make_daily_fixture(
    out_dir: Path,
    *,
    broker_prefix: str = "futu_sim",
    submit_ret: int | None = None,
    accinfo_query_error: str = "",
    broker_sync_status: str = "ok",
    manifest_futu_acc_id_set: bool | None = None,
    broker_acc_id: int = 12345,
    preflight_acc_id: int = 12345,
    broker_tqqq_position_qty: float = 0.0,
    broker_tqqq_open_order_status: str = "",
    broker_tqqq_open_order_remark: str = "manual_tqqq_order",
) -> Path:
    broker_dir = out_dir / ("broker_real" if broker_prefix == "futu_real" else "broker_sim")
    local_summary = {
        "live_signals_enabled": True,
        "bars_seen": 1,
        "calc_log_events": 1,
        "live_signal_rows": 0,
        "order_events": 0,
        "closed_trades": 0,
        "open_positions": 0,
        "pending_orders": 0,
        "daily_net": 0.0,
        "require_live_model_bundle": True,
    }
    write_json(out_dir / f"paper_summary_{SESSION}.json", local_summary)
    write_json(out_dir / f"paper_state_{SESSION}.json", {"daily_net": 0.0})
    if manifest_futu_acc_id_set is None:
        manifest_futu_acc_id_set = broker_prefix == "futu_real"
    write_json(
        out_dir / f"daily_run_manifest_{SESSION}.json",
        {
            "mode": "real" if broker_prefix == "futu_real" else "sim",
            "session_date": SESSION,
            "config": {"broker_max_submit_orders": 1, "futu_acc_id_set": manifest_futu_acc_id_set},
        },
    )
    (out_dir / f"paper_report_{SESSION}.md").write_text("# report\n", encoding="utf-8")
    write_csv(out_dir / f"futu_sub_1m_bars_{SESSION}.csv", [{"time_key": "2026-06-29 09:30:00", "close": 1.0}])
    write_jsonl(out_dir / f"paper_events_{SESSION}.jsonl", [{"type": "started"}])
    write_jsonl(
        out_dir / f"calc_logs_{SESSION}.jsonl",
        [
            {
                "type": "live_signal_engine_ready",
                "session_date": SESSION,
                "deployment_artifact": "data/research/frozen/deployment.json",
                "model_bundle": "data/research/frozen/model_bundle.pkl",
                "model_bundle_loaded": True,
                "threshold_source": "model_bundle",
                "thresholds": {"win": 0.5},
                "soft_fill_threshold": 0.5,
                "feature_columns": 42,
            }
        ],
    )
    write_jsonl(
        out_dir / f"broker_sync_events_{SESSION}.jsonl",
        [{"label": "final", "status": broker_sync_status, "exit_status": 0 if broker_sync_status != "failed" else 1}],
    )

    submit_rows = []
    submit_ret_error = 0
    if submit_ret is not None:
        submit_rows = [{"action": "place_order", "ret": submit_ret, "message": "synthetic"}]
        submit_ret_error = 0 if submit_ret == 0 else 1
    broker_order_rows = []
    if broker_tqqq_open_order_status:
        broker_order_rows = [
            {
                "code": "US.TQQQ",
                "order_status": broker_tqqq_open_order_status,
                "remark": broker_tqqq_open_order_remark,
            }
        ]
    broker_position_rows = []
    if broker_tqqq_position_qty:
        broker_position_rows = [{"code": "US.TQQQ", "qty": broker_tqqq_position_qty}]
    broker_summary = {
        "uses_futu_simulate_only": broker_prefix == "futu_sim",
        "trd_env": "REAL" if broker_prefix == "futu_real" else "SIMULATE",
        "real_preflight": False,
        "real_mutation_enabled": broker_prefix == "futu_real",
        "max_submit_orders": 1,
        "single_active_guard": True,
        "account": {"acc_id": broker_acc_id, "security_firm": "FUTUSECURITIES"},
        "plan_rows": 0,
        "plan_eligible_rows": 0,
        "plan_blocked_by_max_submit_orders": 0,
        "broker_orders_total": len(broker_order_rows),
        "broker_strategy_orders": 0,
        "submit_results": {"rows": len(submit_rows), "ret_ok": 1 if submit_ret == 0 else 0, "ret_error": submit_ret_error},
        "cancel_results": {"rows": 0, "ret_ok": 0, "ret_error": 0},
        "exit_decisions": {"rows": 0},
        "exit_submit_results": {"rows": 0, "ret_ok": 0, "ret_error": 0},
    }
    write_json(broker_dir / f"{broker_prefix}_summary_{SESSION}.json", broker_summary)
    (broker_dir / f"{broker_prefix}_report_{SESSION}.md").write_text("# broker report\n", encoding="utf-8")
    write_csv(broker_dir / f"{broker_prefix}_plan_{SESSION}.csv", [], ["remark"])
    write_csv(broker_dir / f"{broker_prefix}_broker_orders_{SESSION}.csv", broker_order_rows, ["code", "order_status", "remark"])
    write_csv(broker_dir / f"{broker_prefix}_positions_{SESSION}.csv", broker_position_rows, ["code", "qty"])
    accinfo_rows = [{"cash": 20000.0}]
    if accinfo_query_error:
        accinfo_rows = [{"cash": "", "query_error": accinfo_query_error}]
    write_csv(broker_dir / f"{broker_prefix}_accinfo_{SESSION}.csv", accinfo_rows)
    write_csv(broker_dir / f"{broker_prefix}_submit_results_{SESSION}.csv", submit_rows, ["action", "ret", "message"])
    write_csv(broker_dir / f"{broker_prefix}_cancel_results_{SESSION}.csv", [], ["action", "ret", "message"])
    write_csv(broker_dir / f"{broker_prefix}_exit_decisions_{SESSION}.csv", [], ["action"])
    write_csv(broker_dir / f"{broker_prefix}_exit_submit_results_{SESSION}.csv", [], ["action", "ret", "message"])
    write_csv(broker_dir / f"{broker_prefix}_local_ledger.csv", submit_rows, ["action", "ret", "message"])
    if broker_prefix == "futu_real":
        write_json(
            broker_dir / f"real_preflight_check_{SESSION}.json",
            {"passed": True, "summary": {"account": {"acc_id": preflight_acc_id, "security_firm": "FUTUSECURITIES"}}},
        )
        write_csv(out_dir / f"real_order_blotter_{SESSION}.csv", [], ["exec_order_key", "attribution_ok"])
        write_json(
            out_dir / f"real_order_blotter_{SESSION}.json",
            {
                "summary": {
                    "rows": 0,
                    "mutation_rows": 0,
                    "attribution_ok": True,
                    "unattributed_mutation_rows": 0,
                    "session_scoping_ok": True,
                    "unscoped_mutation_rows": 0,
                }
            },
        )
        (out_dir / f"real_order_blotter_{SESSION}.md").write_text("# blotter\n", encoding="utf-8")

    write_csv(out_dir / f"broker_local_reconciliation_{SESSION}.csv", [], ["status"])
    write_json(out_dir / f"broker_local_reconciliation_{SESSION}.json", {"summary": {"rows": 0}})
    (out_dir / f"broker_local_reconciliation_{SESSION}.md").write_text("# reconciliation\n", encoding="utf-8")
    return broker_dir


def test_daily_futu_checker_passes_when_broker_api_returns_ok(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, submit_ret=0)

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is True
    assert report["checks"]["broker_submit_no_ret_errors"]["pass"] is True


def test_daily_futu_checker_fails_on_broker_submit_ret_error(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, submit_ret=-1)

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["checks"]["broker_submit_no_ret_errors"] == {
        "pass": False,
        "detail": "summary=1 file=1",
    }


def test_daily_futu_checker_fails_on_broker_accinfo_query_error(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, accinfo_query_error="synthetic account query failure")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["checks"]["broker_accinfo_query_ok"] == {"pass": False, "detail": "1"}


def test_daily_futu_checker_fails_on_broker_sync_failure_event(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_sync_status="failed")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["checks"]["broker_sync_no_failures"] == {"pass": False, "detail": "1"}


def test_daily_futu_checker_fails_on_malformed_calc_jsonl(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path)
    calc_path = tmp_path / f"calc_logs_{SESSION}.jsonl"
    calc_path.write_text(calc_path.read_text(encoding="utf-8") + "{bad json}\n", encoding="utf-8")
    summary_path = tmp_path / f"paper_summary_{SESSION}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["calc_log_events"] = 2
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["checks"]["local_calc_parse_ok"] == {"pass": False, "detail": "1"}


def test_daily_futu_checker_requires_session_scoped_calc_logs(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path)
    write_jsonl(
        tmp_path / f"calc_logs_{SESSION}.jsonl",
        [
            {
                "type": "live_signal_engine_ready",
                "session_date": "2026-06-28",
                "deployment_artifact": "data/research/frozen/deployment.json",
                "model_bundle": "data/research/frozen/model_bundle.pkl",
                "model_bundle_loaded": True,
                "threshold_source": "model_bundle",
                "thresholds": {"win": 0.5},
                "soft_fill_threshold": 0.5,
                "feature_columns": 42,
            }
        ],
    )

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["checks"]["local_calc_events_session_scoped"] == {"pass": False, "detail": "1"}


def test_daily_futu_checker_requires_live_signal_ready_calc_event(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path)
    write_jsonl(
        tmp_path / f"calc_logs_{SESSION}.jsonl",
        [{"type": "signal_scan_no_raw_candidates", "session_date": SESSION}],
    )

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["checks"]["local_calc_live_signal_engine_ready_present"] == {"pass": False, "detail": "ready_events=0"}


def test_daily_futu_checker_requires_ready_calc_audit_fields(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path)
    write_jsonl(
        tmp_path / f"calc_logs_{SESSION}.jsonl",
        [{"type": "live_signal_engine_ready", "session_date": SESSION, "model_bundle_loaded": True}],
    )

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["checks"]["local_calc_ready_audit_fields_present"]["pass"] is False
    assert "model_bundle" in report["checks"]["local_calc_ready_audit_fields_present"]["detail"]


def test_daily_futu_checker_fails_on_malformed_broker_sync_jsonl(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path)
    events_path = tmp_path / f"broker_sync_events_{SESSION}.jsonl"
    events_path.write_text(events_path.read_text(encoding="utf-8") + "[]\n", encoding="utf-8")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["checks"]["broker_sync_events_parse_ok"] == {"pass": False, "detail": "1"}


def test_daily_futu_checker_fails_on_malformed_broker_submit_csv(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path)
    submit_path = broker_dir / f"futu_sim_submit_results_{SESSION}.csv"
    submit_path.write_text('"unterminated\n', encoding="utf-8")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["checks"]["broker_submit_parse_ok"]["pass"] is False
    assert report["checks"]["broker_submit_parse_ok"]["detail"].startswith("parse_error:")


def test_daily_futu_checker_fails_on_empty_required_broker_csv(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path)
    positions_path = broker_dir / f"futu_sim_positions_{SESSION}.csv"
    positions_path.write_text("", encoding="utf-8")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["checks"]["broker_positions_parse_ok"] == {"pass": False, "detail": "empty"}


def test_daily_futu_checker_requires_ledger_cover_current_session_mutations(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, submit_ret=0)
    write_csv(
        broker_dir / "futu_sim_local_ledger.csv",
        [{"action": "place_order", "ret": 0, "message": "old", "session_date": "2026-06-28"}],
    )

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")

    assert report["passed"] is False
    assert report["counts"]["broker_api_mutation_rows"] == 1
    assert report["counts"]["broker_ledger_mutation_rows"] == 0
    assert report["checks"]["broker_ledger_covers_mutations"] == {
        "pass": False,
        "detail": "ledger_session_mutations=0 api_mutations=1",
    }


def test_daily_futu_real_checker_requires_passed_preflight_check(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is True
    assert report["checks"]["real_preflight_check_passed"] == {"pass": True, "detail": "True"}
    assert report["checks"]["manifest_real_account_set"] == {"pass": True, "detail": "True"}
    assert report["checks"]["real_preflight_account_matches_broker"] == {
        "pass": True,
        "detail": "preflight_acc_id=12345 broker_acc_id=12345",
    }
    assert report["checks"]["broker_real_daily_executor_mode"]["pass"] is True


def test_daily_futu_real_checker_requires_manifest_account_gate(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real", manifest_futu_acc_id_set=False)

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["manifest_real_account_set"] == {"pass": False, "detail": "False"}


def test_daily_futu_real_checker_requires_manifest_submit_cap(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real")
    manifest_path = tmp_path / f"daily_run_manifest_{SESSION}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["config"]["broker_max_submit_orders"] = 0
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["manifest_broker_max_submit_orders_positive"] == {
        "pass": False,
        "detail": "broker_max_submit_orders=0",
    }


def test_daily_futu_real_checker_requires_preflight_account_match(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real", broker_acc_id=12345, preflight_acc_id=67890)

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["real_preflight_account_matches_broker"] == {
        "pass": False,
        "detail": "preflight_acc_id=67890 broker_acc_id=12345",
    }


def test_daily_futu_real_checker_rejects_preflight_only_broker_summary(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real")
    summary_path = broker_dir / f"futu_real_summary_{SESSION}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["real_preflight"] = True
    summary["real_mutation_enabled"] = False
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["broker_real_daily_executor_mode"] == {
        "pass": False,
        "detail": "real_preflight=True real_mutation_enabled=False",
    }


def test_daily_futu_real_checker_requires_positive_max_submit_orders(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real")
    summary_path = broker_dir / f"futu_real_summary_{SESSION}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["max_submit_orders"] = 0
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["broker_real_max_submit_orders_positive"] == {
        "pass": False,
        "detail": "max_submit_orders=0",
    }


def test_daily_futu_real_checker_requires_single_active_guard(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real")
    summary_path = broker_dir / f"futu_real_summary_{SESSION}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["single_active_guard"] = False
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["broker_real_single_active_guard_enabled"] == {
        "pass": False,
        "detail": "single_active_guard=False",
    }


def test_daily_futu_real_checker_requires_flat_position_at_end(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real", broker_tqqq_position_qty=7)

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["broker_real_flat_position_at_end"] == {
        "pass": False,
        "detail": "qty=7.0 rows=1",
    }


def test_daily_futu_real_checker_requires_no_open_tqqq_orders_at_end(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real", broker_tqqq_open_order_status="SUBMITTED")

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["broker_real_no_open_orders_at_end"] == {
        "pass": False,
        "detail": "total=1 strategy=0 non_strategy=1",
    }


def test_daily_futu_real_checker_requires_mutation_records_attributed(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real")
    summary_path = broker_dir / f"futu_real_summary_{SESSION}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["submit_results"] = {"rows": 1, "ret_ok": 1, "ret_error": 0}
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    unattributed = [{"action": "place_order", "ret": 0, "message": "ok", "session_date": SESSION}]
    write_csv(broker_dir / f"futu_real_submit_results_{SESSION}.csv", unattributed)
    write_csv(broker_dir / "futu_real_local_ledger.csv", unattributed)

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["broker_mutation_records_attributed"] == {"pass": False, "detail": "1"}
    assert report["checks"]["broker_ledger_mutations_attributed"] == {"pass": False, "detail": "1"}


def test_daily_futu_real_checker_requires_session_scoped_mutation_records(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real")
    summary_path = broker_dir / f"futu_real_summary_{SESSION}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["submit_results"] = {"rows": 1, "ret_ok": 1, "ret_error": 0}
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    unscoped = [{"exec_order_key": "abc123", "remark": "nugget_tqqq_pct0088:abc123", "action": "place_order", "ret": 0, "message": "ok"}]
    write_csv(broker_dir / f"futu_real_submit_results_{SESSION}.csv", unscoped)
    write_csv(broker_dir / "futu_real_local_ledger.csv", unscoped)
    write_csv(tmp_path / f"real_order_blotter_{SESSION}.csv", [{"exec_order_key": "abc123", "attribution_ok": True}])
    write_json(
        tmp_path / f"real_order_blotter_{SESSION}.json",
        {
            "summary": {
                "rows": 1,
                "mutation_rows": 2,
                "attribution_ok": True,
                "unattributed_mutation_rows": 0,
                "session_scoping_ok": False,
                "unscoped_mutation_rows": 2,
            }
        },
    )

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["counts"]["broker_api_mutation_unscoped_rows"] == 1
    assert report["counts"]["broker_ledger_mutation_unscoped_rows"] == 1
    assert report["checks"]["broker_mutation_records_session_scoped"] == {"pass": False, "detail": "1"}
    assert report["checks"]["broker_ledger_mutations_session_scoped"] == {"pass": False, "detail": "1"}
    assert report["checks"]["real_order_blotter_session_scoping_ok"] == {"pass": False, "detail": "unscoped=2"}


def test_daily_futu_real_checker_rejects_duplicate_successful_entry_submit_key(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real")
    key = "abc123"
    summary_path = broker_dir / f"futu_real_summary_{SESSION}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["submit_results"] = {"rows": 2, "ret_ok": 2, "ret_error": 0}
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    duplicate_rows = [
        {"exec_order_key": key, "remark": f"nugget_tqqq_pct0088:{key}", "action": "place_order", "ret": 0, "message": "ok", "session_date": SESSION},
        {"exec_order_key": key, "remark": f"nugget_tqqq_pct0088:{key}", "action": "place_order", "ret": 0, "message": "ok", "session_date": SESSION},
    ]
    write_csv(broker_dir / f"futu_real_submit_results_{SESSION}.csv", duplicate_rows)
    write_csv(broker_dir / "futu_real_local_ledger.csv", duplicate_rows)
    write_csv(tmp_path / f"real_order_blotter_{SESSION}.csv", [{"exec_order_key": key, "attribution_ok": True}])
    write_json(
        tmp_path / f"real_order_blotter_{SESSION}.json",
        {
            "summary": {
                "rows": 1,
                "mutation_rows": 4,
                "attribution_ok": True,
                "unattributed_mutation_rows": 0,
                "session_scoping_ok": True,
                "unscoped_mutation_rows": 0,
            }
        },
    )

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["broker_entry_submit_keys_unique"] == {"pass": False, "detail": key}


def test_daily_futu_real_checker_rejects_duplicate_successful_exit_submit_key(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real")
    key = "abc123"
    summary_path = broker_dir / f"futu_real_summary_{SESSION}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["exit_submit_results"] = {"rows": 2, "ret_ok": 2, "ret_error": 0}
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    duplicate_rows = [
        {"exec_order_key": key, "remark": f"nugget_tqqq_pct0088:exit:{key}", "action": "place_exit_order", "ret": 0, "message": "ok", "session_date": SESSION},
        {"exec_order_key": key, "remark": f"nugget_tqqq_pct0088:exit:{key}", "action": "place_exit_order", "ret": 0, "message": "ok", "session_date": SESSION},
    ]
    write_csv(broker_dir / f"futu_real_exit_submit_results_{SESSION}.csv", duplicate_rows)
    write_csv(broker_dir / "futu_real_local_ledger.csv", duplicate_rows)
    write_csv(tmp_path / f"real_order_blotter_{SESSION}.csv", [{"exec_order_key": key, "attribution_ok": True}])
    write_json(
        tmp_path / f"real_order_blotter_{SESSION}.json",
        {
            "summary": {
                "rows": 1,
                "mutation_rows": 4,
                "attribution_ok": True,
                "unattributed_mutation_rows": 0,
                "session_scoping_ok": True,
                "unscoped_mutation_rows": 0,
            }
        },
    )

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is False
    assert report["checks"]["broker_exit_submit_keys_unique"] == {"pass": False, "detail": key}


def test_daily_futu_real_checker_accepts_attributed_mutation_records(tmp_path: Path) -> None:
    broker_dir = make_daily_fixture(tmp_path, broker_prefix="futu_real")
    summary_path = broker_dir / f"futu_real_summary_{SESSION}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["submit_results"] = {"rows": 1, "ret_ok": 1, "ret_error": 0}
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    attributed = [
        {
            "submitted_at_utc": "2026-06-29T14:00:00+00:00",
            "exec_order_key": "abc123",
            "remark": "nugget_tqqq_pct0088:abc123",
            "action": "place_order",
            "ret": 0,
            "message": "ok",
            "session_date": SESSION,
        }
    ]
    write_csv(broker_dir / f"futu_real_submit_results_{SESSION}.csv", attributed)
    write_csv(broker_dir / "futu_real_local_ledger.csv", attributed)
    write_csv(tmp_path / f"real_order_blotter_{SESSION}.csv", [{"exec_order_key": "abc123", "attribution_ok": True}])
    write_json(
        tmp_path / f"real_order_blotter_{SESSION}.json",
        {
            "summary": {
                "rows": 1,
                "mutation_rows": 2,
                "attribution_ok": True,
                "unattributed_mutation_rows": 0,
                "session_scoping_ok": True,
                "unscoped_mutation_rows": 0,
            }
        },
    )

    report = build_check(SESSION, tmp_path, broker_dir=broker_dir, broker_prefix="futu_real")

    assert report["passed"] is True
    assert report["checks"]["broker_mutation_records_attributed"] == {"pass": True, "detail": "0"}
    assert report["checks"]["broker_ledger_mutations_attributed"] == {"pass": True, "detail": "0"}
    assert report["checks"]["broker_mutation_records_session_scoped"] == {"pass": True, "detail": "0"}
    assert report["checks"]["broker_ledger_mutations_session_scoped"] == {"pass": True, "detail": "0"}


def make_real_preflight_fixture(
    out_dir: Path,
    *,
    accinfo_query_error: str = "",
    tqqq_position_qty: int = 0,
    open_tqqq_order: bool = False,
) -> None:
    broker_orders_total = 1 if open_tqqq_order else 0
    summary = {
        "mode": "real_preflight",
        "trd_env": "REAL",
        "real_preflight": True,
        "real_mutation_enabled": False,
        "uses_futu_simulate_only": False,
        "account": {"acc_id": 12345, "security_firm": "FUTUSECURITIES"},
        "accounts_seen": 1,
        "plan_rows": 0,
        "broker_orders_total": broker_orders_total,
        "broker_strategy_orders": 0,
        "submit_results": {"rows": 0, "ret_ok": 0, "ret_error": 0},
        "cancel_results": {"rows": 0, "ret_ok": 0, "ret_error": 0},
        "exit_submit_results": {"rows": 0, "ret_ok": 0, "ret_error": 0},
    }
    write_json(out_dir / f"futu_real_summary_{SESSION}.json", summary)
    (out_dir / f"futu_real_report_{SESSION}.md").write_text("# real preflight\n", encoding="utf-8")
    write_csv(out_dir / f"futu_real_plan_{SESSION}.csv", [], ["remark"])
    order_rows = []
    if open_tqqq_order:
        order_rows = [{"code": "US.TQQQ", "order_status": "SUBMITTED", "remark": "manual_tqqq_order"}]
    write_csv(out_dir / f"futu_real_broker_orders_{SESSION}.csv", order_rows, ["code", "order_status", "remark"])
    write_csv(out_dir / f"futu_real_positions_{SESSION}.csv", [{"code": "US.TQQQ", "qty": tqqq_position_qty}])
    accinfo_row = {"cash": 20000.0}
    if accinfo_query_error:
        accinfo_row["query_error"] = accinfo_query_error
    write_csv(out_dir / f"futu_real_accinfo_{SESSION}.csv", [accinfo_row])
    write_csv(out_dir / f"futu_real_submit_results_{SESSION}.csv", [], ["action", "ret", "message"])
    write_csv(out_dir / f"futu_real_cancel_results_{SESSION}.csv", [], ["action", "ret", "message"])
    write_csv(out_dir / f"futu_real_exit_decisions_{SESSION}.csv", [], ["action"])
    write_csv(out_dir / f"futu_real_exit_submit_results_{SESSION}.csv", [], ["action", "ret", "message"])
    write_csv(out_dir / "futu_real_local_ledger.csv", [], ["action", "ret", "message"])


def test_real_preflight_checker_passes_for_read_only_real_snapshot(tmp_path: Path) -> None:
    make_real_preflight_fixture(tmp_path)

    report = build_preflight_check(SESSION, tmp_path)

    assert report["passed"] is True
    assert report["checks"]["real_preflight_mode"]["pass"] is True
    assert report["checks"]["no_mutation_results"]["pass"] is True


def test_real_preflight_checker_validates_expected_account_id(tmp_path: Path) -> None:
    make_real_preflight_fixture(tmp_path)

    report = build_preflight_check(SESSION, tmp_path, expected_acc_id=67890)

    assert report["passed"] is False
    assert report["expected_acc_id"] == 67890
    assert report["checks"]["real_account_matches_expected"] == {
        "pass": False,
        "detail": "selected_acc_id=12345 expected_acc_id=67890",
    }


def test_real_preflight_checker_fails_on_account_query_error(tmp_path: Path) -> None:
    make_real_preflight_fixture(tmp_path, accinfo_query_error="synthetic account query failure")

    report = build_preflight_check(SESSION, tmp_path)

    assert report["passed"] is False
    assert report["checks"]["accinfo_query_ok"] == {"pass": False, "detail": "1"}


def test_real_preflight_checker_fails_on_existing_tqqq_position(tmp_path: Path) -> None:
    make_real_preflight_fixture(tmp_path, tqqq_position_qty=10)

    report = build_preflight_check(SESSION, tmp_path)

    assert report["passed"] is False
    assert report["checks"]["no_tqqq_position"] == {"pass": False, "detail": "qty=10.0 rows=1"}


def test_real_preflight_checker_fails_on_open_tqqq_order(tmp_path: Path) -> None:
    make_real_preflight_fixture(tmp_path, open_tqqq_order=True)

    report = build_preflight_check(SESSION, tmp_path)

    assert report["passed"] is False
    assert report["checks"]["no_tqqq_open_orders"] == {
        "pass": False,
        "detail": "total=1 strategy=0 non_strategy=1",
    }
