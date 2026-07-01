from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.write_tqqq_daily_run_index import build_index


SESSION = "2026-06-29"
DEPLOYMENT_ARTIFACT = "/tmp/tqqq_live_deployment_artifact.json"
MODEL_BUNDLE = "/tmp/tqqq_live_model_bundle.joblib"
REAL_MUTATION_COLUMNS = [
    "submitted_at_utc",
    "exec_order_key",
    "session_date",
    "remark",
    "code",
    "side",
    "qty",
    "price",
    "action",
    "ret",
]


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def make_local_files(out_dir: Path, *, mode: str, check_name: str, check_payload: dict[str, object]) -> None:
    run_log = out_dir / "logs" / f"{mode}_runner_{SESSION}_20260629T140000Z.log"
    run_log.parent.mkdir(parents=True, exist_ok=True)
    run_log.write_text("started\n", encoding="utf-8")
    write_json(
        out_dir / f"daily_run_manifest_{SESSION}.json",
        {"mode": mode, "session_date": SESSION, "inputs": {"run_log": {"path": str(run_log)}}},
    )
    write_json(
        out_dir / f"paper_summary_{SESSION}.json",
        {
            "bars_seen": 1,
            "live_signal_rows": 0,
            "calc_log_events": 1,
            "order_events": 0,
            "closed_trades": 0,
            "daily_net": 0.0,
            "open_positions": 0,
            "pending_orders": 0,
        },
    )
    write_json(out_dir / f"paper_state_{SESSION}.json", {"daily_net": 0.0})
    (out_dir / f"paper_report_{SESSION}.md").write_text("# report\n", encoding="utf-8")
    write_csv(out_dir / f"futu_sub_1m_bars_{SESSION}.csv", [{"time_key": "2026-06-29 09:30:00", "close": 1.0}])
    write_jsonl(out_dir / f"calc_logs_{SESSION}.jsonl", [{"type": "ready"}])
    write_jsonl(out_dir / f"paper_events_{SESSION}.jsonl", [{"type": "started"}])
    write_csv(out_dir / f"live_signal_candidates_{SESSION}.csv", [], ["signal_index"])
    write_csv(out_dir / f"paper_orders_{SESSION}.csv", [], ["order_id"])
    write_csv(out_dir / f"paper_trades_{SESSION}.csv", [], ["trade_id"])
    write_json(out_dir / check_name, check_payload)


def write_real_calc_and_manifest(
    out_dir: Path,
    *,
    deployment_artifact: str = DEPLOYMENT_ARTIFACT,
    model_bundle: str = MODEL_BUNDLE,
    calc_model_bundle: str | None = None,
) -> None:
    run_log = out_dir / "logs" / f"real_runner_{SESSION}_20260629T140000Z.log"
    run_log.parent.mkdir(parents=True, exist_ok=True)
    run_log.write_text("started\n", encoding="utf-8")
    write_json(
        out_dir / f"daily_run_manifest_{SESSION}.json",
        {
            "mode": "real",
            "session_date": SESSION,
            "inputs": {
                "run_log": {"path": str(run_log)},
                "live_deployment_artifact": {"path": deployment_artifact},
                "live_model_bundle": {"path": model_bundle},
            },
        },
    )
    write_jsonl(
        out_dir / f"calc_logs_{SESSION}.jsonl",
        [
            {
                "type": "live_signal_engine_ready",
                "session_date": SESSION,
                "deployment_artifact": deployment_artifact,
                "model_bundle": calc_model_bundle or model_bundle,
                "model_bundle_loaded": True,
                "threshold_source": "deployment_artifact",
                "thresholds": {"soft_fill": 0.5},
                "soft_fill_threshold": 0.5,
                "feature_columns": 12,
            }
        ],
    )


def real_index_args(out_dir: Path, broker_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(
        mode="real",
        session_date=SESSION,
        out_dir=out_dir,
        broker_dir=broker_dir,
        broker_prefix="futu_real",
    )


def write_empty_real_mutation_records(broker_dir: Path) -> None:
    write_csv(broker_dir / f"futu_real_submit_results_{SESSION}.csv", [], REAL_MUTATION_COLUMNS)
    write_csv(broker_dir / f"futu_real_cancel_results_{SESSION}.csv", [], REAL_MUTATION_COLUMNS)
    write_csv(broker_dir / f"futu_real_exit_submit_results_{SESSION}.csv", [], REAL_MUTATION_COLUMNS)
    write_csv(broker_dir / "futu_real_local_ledger.csv", [], REAL_MUTATION_COLUMNS)


def test_daily_run_index_summarizes_live_pass(tmp_path: Path) -> None:
    make_local_files(tmp_path, mode="live", check_name=f"daily_check_{SESSION}.json", check_payload={"passed": True, "checks": {}})

    index = build_index(argparse.Namespace(mode="live", session_date=SESSION, out_dir=tmp_path, broker_dir=None, broker_prefix=None))

    assert index["status"] == "PASS"
    assert index["manifest_mode_matches"] is True
    assert index["counts"]["bars_rows"] == 1
    assert index["failed_checks"] == []
    assert index["files"]["calc_logs"]["is_file"] is True
    assert len(index["files"]["calc_logs"]["sha256"]) == 64
    assert index["files"]["calc_logs"]["mtime_utc"]
    assert index["files"]["run_log"]["is_file"] is True
    assert len(index["files"]["run_log"]["sha256"]) == 64


def test_daily_run_index_keeps_failed_check_details(tmp_path: Path) -> None:
    make_local_files(
        tmp_path,
        mode="live",
        check_name=f"daily_check_{SESSION}.json",
        check_payload={"passed": False, "checks": {"flat_at_end": {"pass": False, "detail": "open_positions=1"}}},
    )

    index = build_index(argparse.Namespace(mode="live", session_date=SESSION, out_dir=tmp_path, broker_dir=None, broker_prefix=None))

    assert index["status"] == "FAIL"
    assert index["failed_checks"] == [{"check": "flat_at_end", "detail": "open_positions=1"}]


def test_daily_run_index_falls_back_to_latest_runner_log_when_manifest_has_no_log_path(tmp_path: Path) -> None:
    make_local_files(
        tmp_path,
        mode="live",
        check_name=f"daily_check_{SESSION}.json",
        check_payload={"passed": True, "checks": {}},
    )
    write_json(tmp_path / f"daily_run_manifest_{SESSION}.json", {"mode": "live", "session_date": SESSION})

    index = build_index(argparse.Namespace(mode="live", session_date=SESSION, out_dir=tmp_path, broker_dir=None, broker_prefix=None))

    assert index["files"]["run_log"]["exists"] is True
    assert len(index["files"]["run_log"]["sha256"]) == 64


def test_daily_run_index_summarizes_broker_sim_counts(tmp_path: Path) -> None:
    broker_dir = tmp_path / "broker_sim"
    make_local_files(
        tmp_path,
        mode="sim",
        check_name=f"daily_futu_sim_check_{SESSION}.json",
        check_payload={"passed": True, "checks": {}},
    )
    write_jsonl(tmp_path / f"broker_sync_events_{SESSION}.jsonl", [{"status": "ok"}])
    write_csv(tmp_path / f"broker_local_reconciliation_{SESSION}.csv", [], ["status"])
    write_json(tmp_path / f"broker_local_reconciliation_{SESSION}.json", {"summary": {"rows": 0}})
    (tmp_path / f"broker_local_reconciliation_{SESSION}.md").write_text("# recon\n", encoding="utf-8")
    write_json(broker_dir / f"futu_sim_summary_{SESSION}.json", {"mode": "dry_run_sync", "broker_orders_total": 0})
    (broker_dir / f"futu_sim_report_{SESSION}.md").write_text("# broker\n", encoding="utf-8")
    write_csv(broker_dir / f"futu_sim_broker_orders_{SESSION}.csv", [], ["order_id"])
    write_csv(broker_dir / f"futu_sim_positions_{SESSION}.csv", [], ["code"])
    write_csv(broker_dir / f"futu_sim_accinfo_{SESSION}.csv", [], ["cash"])
    write_csv(broker_dir / f"futu_sim_submit_results_{SESSION}.csv", [], ["ret"])
    write_csv(broker_dir / f"futu_sim_cancel_results_{SESSION}.csv", [], ["ret"])
    write_csv(broker_dir / f"futu_sim_exit_decisions_{SESSION}.csv", [], ["action"])
    write_csv(broker_dir / f"futu_sim_exit_submit_results_{SESSION}.csv", [], ["ret"])
    write_csv(broker_dir / "futu_sim_local_ledger.csv", [], ["ret"])

    index = build_index(
        argparse.Namespace(mode="sim", session_date=SESSION, out_dir=tmp_path, broker_dir=broker_dir, broker_prefix="futu_sim")
    )

    assert index["status"] == "PASS"
    assert index["counts"]["broker_sync_event_rows"] == 1
    assert index["counts"]["broker_order_rows"] == 0
    assert len(index["files"]["broker_orders"]["sha256"]) == 64
    assert len(index["files"]["broker_ledger"]["sha256"]) == 64


def test_daily_run_index_real_fails_when_calc_model_does_not_match_manifest(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    broker_dir = daily / "broker_real"
    make_local_files(
        daily,
        mode="real",
        check_name=f"daily_futu_real_check_{SESSION}.json",
        check_payload={"passed": True, "checks": {}},
    )
    write_real_calc_and_manifest(daily, calc_model_bundle="/tmp/wrong_model_bundle.joblib")
    write_empty_real_mutation_records(broker_dir)

    index = build_index(real_index_args(daily, broker_dir))

    assert index["status"] == "FAIL"
    assert any(item["check"] == "index_calc_model_bundle_matches_manifest" for item in index["failed_index_checks"])


def test_daily_run_index_real_fails_when_broker_mutation_record_lacks_replay_values(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    broker_dir = daily / "broker_real"
    make_local_files(
        daily,
        mode="real",
        check_name=f"daily_futu_real_check_{SESSION}.json",
        check_payload={"passed": True, "checks": {}},
    )
    write_real_calc_and_manifest(daily)
    write_csv(
        broker_dir / f"futu_real_submit_results_{SESSION}.csv",
        [
            {
                "submitted_at_utc": "2026-06-29T13:30:00+00:00",
                "exec_order_key": "",
                "session_date": SESSION,
                "remark": "nugget-test",
                "code": "US.TQQQ",
                "side": "BUY",
                "qty": 10,
                "price": 100.0,
                "action": "place_order",
                "ret": 0,
            }
        ],
        REAL_MUTATION_COLUMNS,
    )
    write_csv(broker_dir / f"futu_real_cancel_results_{SESSION}.csv", [], REAL_MUTATION_COLUMNS)
    write_csv(broker_dir / f"futu_real_exit_submit_results_{SESSION}.csv", [], REAL_MUTATION_COLUMNS)
    write_csv(broker_dir / "futu_real_local_ledger.csv", [], REAL_MUTATION_COLUMNS)

    index = build_index(real_index_args(daily, broker_dir))

    assert index["status"] == "FAIL"
    assert any(item["check"] == "index_order_record_values_present:broker_submit_results" for item in index["failed_index_checks"])
    value_summary = index["index_evidence"]["order_record_summary"]["broker_submit_results"][
        "missing_required_value_summary"
    ]
    assert value_summary["rows_with_missing_required_values"] == 1
    assert value_summary["samples"][0]["missing"] == ["exec_order_key"]


def test_daily_run_index_summarizes_real_final_status_artifacts(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    broker_dir = daily / "broker_real"
    health_dir = tmp_path / "health"
    ops_root = tmp_path / "ops"
    production_root = tmp_path / "production"
    status_root = tmp_path / "status"
    archive_root = tmp_path / "archives"
    make_local_files(
        daily,
        mode="real",
        check_name=f"daily_futu_real_check_{SESSION}.json",
        check_payload={"passed": True, "checks": {}},
    )
    write_real_calc_and_manifest(daily)
    write_jsonl(daily / f"broker_sync_events_{SESSION}.jsonl", [{"status": "ok"}])
    write_csv(daily / f"broker_local_reconciliation_{SESSION}.csv", [], ["status"])
    write_json(daily / f"broker_local_reconciliation_{SESSION}.json", {"summary": {"rows": 0}})
    (daily / f"broker_local_reconciliation_{SESSION}.md").write_text("# recon\n", encoding="utf-8")
    write_csv(daily / f"real_order_blotter_{SESSION}.csv", [], ["status"])
    write_json(daily / f"real_order_blotter_{SESSION}.json", {"summary": {"rows": 0}})
    (daily / f"real_order_blotter_{SESSION}.md").write_text("# blotter\n", encoding="utf-8")
    write_json(daily / f"real_daily_exit_summary_{SESSION}.json", {"decision": "CLEAN_EXIT"})
    (daily / f"real_daily_exit_summary_{SESSION}.md").write_text("# exit\n", encoding="utf-8")
    write_json(broker_dir / f"futu_real_summary_{SESSION}.json", {"trd_env": "REAL", "broker_orders_total": 0})
    (broker_dir / f"futu_real_report_{SESSION}.md").write_text("# broker\n", encoding="utf-8")
    write_csv(broker_dir / f"futu_real_broker_orders_{SESSION}.csv", [], ["order_id"])
    write_csv(broker_dir / f"futu_real_positions_{SESSION}.csv", [], ["code"])
    write_csv(broker_dir / f"futu_real_accinfo_{SESSION}.csv", [], ["cash"])
    write_csv(broker_dir / f"futu_real_submit_results_{SESSION}.csv", [], REAL_MUTATION_COLUMNS)
    write_csv(broker_dir / f"futu_real_cancel_results_{SESSION}.csv", [], REAL_MUTATION_COLUMNS)
    write_csv(broker_dir / f"futu_real_exit_decisions_{SESSION}.csv", [], ["action"])
    write_csv(broker_dir / f"futu_real_exit_submit_results_{SESSION}.csv", [], REAL_MUTATION_COLUMNS)
    write_csv(broker_dir / "futu_real_local_ledger.csv", [], REAL_MUTATION_COLUMNS)
    write_json(broker_dir / f"real_preflight_check_{SESSION}.json", {"passed": True})
    write_json(health_dir / f"futu_real_broker_health_check_{SESSION}.json", {"passed": True})
    write_json(health_dir / f"futu_real_summary_{SESSION}.json", {"trd_env": "REAL"})
    (health_dir / f"futu_real_broker_health_check_{SESSION}.md").write_text("# health\n", encoding="utf-8")
    write_json(ops_root / SESSION / f"real_ops_audit_post_run_{SESSION}.json", {"decision": "GO"})
    (ops_root / SESSION / f"real_ops_audit_post_run_{SESSION}.md").write_text("# ops\n", encoding="utf-8")
    write_json(production_root / SESSION / f"production_readiness_{SESSION}.json", {"decision": "READY_FOR_REAL_DAILY"})
    (production_root / SESSION / f"production_readiness_{SESSION}.md").write_text("# prod\n", encoding="utf-8")
    write_json(status_root / SESSION / f"real_daily_status_{SESSION}.json", {"decision": "DAY_COMPLETE"})
    (status_root / SESSION / f"real_daily_status_{SESSION}.md").write_text("# status\n", encoding="utf-8")
    write_json(
        archive_root / SESSION / "rerun_archive_20260629T140000Z" / f"rerun_archive_manifest_{SESSION}.json",
        {"decision": "ARCHIVED_EXISTING_OUTPUTS", "entries": [{"source_key": "calc_logs"}]},
    )

    index = build_index(
        argparse.Namespace(
            mode="real",
            session_date=SESSION,
            out_dir=daily,
            broker_dir=broker_dir,
            broker_prefix="futu_real",
            health_dir=health_dir,
            ops_audit_root=ops_root,
            production_root=production_root,
            operator_status_root=status_root,
            rerun_archive_root=archive_root,
        )
    )

    assert index["status"] == "PASS"
    assert index["failed_index_checks"] == []
    assert index["index_evidence"]["calc_log_summary"]["live_signal_engine_ready_rows"] == 1
    assert (
        index["index_evidence"]["manifest_summary"]["live_deployment_artifact_path"]
        == DEPLOYMENT_ARTIFACT
    )
    assert index["counts"]["rerun_archive_entries"] == 1
    for key in [
        "health_check",
        "health_summary",
        "post_run_ops_audit",
        "production_readiness",
        "operator_status",
        "exit_summary",
        "rerun_archive_manifest",
    ]:
        assert index["files"][key]["is_file"] is True
        assert len(index["files"][key]["sha256"]) == 64
