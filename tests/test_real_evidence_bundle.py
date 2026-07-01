from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.archive_tqqq_real_daily_evidence_bundle import ORDER_RECORD_REQUIRED_CSV_COLUMNS, build_bundle, render_markdown


SESSION = "2026-06-29"
EXIT_SUMMARY_STATUS_KEYS = [
    "launch_preview",
    "readiness",
    "preflight",
    "preflight_checker",
    "pre_open_ops_audit",
    "deployment_artifact",
    "model_bundle",
    "manifest",
    "broker_sync",
    "live_runner",
    "reconciliation",
    "order_blotter",
    "daily_checker",
    "health_snapshot",
    "health_checker",
    "ops_audit",
    "production_audit",
    "operator_status",
    "final_index",
    "final_evidence_bundle",
]


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_csv(path: Path, header: str = "col\n") -> None:
    write_text(path, header)


def write_required_order_csv(path: Path, key: str) -> None:
    columns = ORDER_RECORD_REQUIRED_CSV_COLUMNS[key]
    write_csv(path, ",".join(columns) + "\n")


def args_for(tmp_path: Path) -> argparse.Namespace:
    daily_out_dir = tmp_path / "daily"
    return argparse.Namespace(
        session_date=SESSION,
        out_root=tmp_path / "bundle_root",
        out_dir=tmp_path / "bundle",
        daily_out_dir=daily_out_dir,
        broker_dir=daily_out_dir / "broker_real",
        readiness_report=tmp_path / "readiness.json",
        launch_preview=tmp_path / "launch_preview.json",
        launch_refusal=tmp_path / "launch_refusal.json",
        pretrade_checklist=tmp_path / "pretrade_checklist.json",
        pretrade_checklist_bundle_link=tmp_path / "pretrade_checklist_bundle_link.json",
        preflight_report=tmp_path / "preflight.json",
        health_dir=tmp_path / "health",
        health_report=tmp_path / "health" / f"futu_real_broker_health_check_{SESSION}.json",
        pre_open_audit=tmp_path / "pre_open_audit.json",
        post_run_audit=tmp_path / "post_run_audit.json",
        daily_index=daily_out_dir / f"daily_run_index_{SESSION}.json",
        production_readiness=tmp_path / "production.json",
        operator_status=tmp_path / "status.json",
        rerun_archive_root=tmp_path / "archives",
        launchd_out_root=tmp_path / "launchd",
        emergency_root=tmp_path / "emergency",
        emergency_out_dir=None,
        emergency_check=None,
    )


def write_complete_fixture(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    broker = daily / "broker_real"
    health = tmp_path / "health"
    write_json(tmp_path / "readiness.json", {"passed": True, "mode": "real", "session_date": SESSION})
    write_json(tmp_path / "launch_preview.json", {"decision": "READY_TO_LAUNCH", "session_date": SESSION})
    write_json(
        tmp_path / "pretrade_checklist.json",
        {
            "schema_version": 1,
            "decision": "READY_FOR_BROKER_PREFLIGHT",
            "passed": True,
            "broker_calls_executed": False,
            "session_date": SESSION,
        },
    )
    write_json(
        tmp_path / "pretrade_checklist_bundle_link.json",
        {
            "schema_version": 1,
            "hash_matches": True,
            "session_date": SESSION,
        },
    )
    write_json(tmp_path / "preflight.json", {"passed": True, "session_date": SESSION})
    write_json(tmp_path / "pre_open_audit.json", {"decision": "GO", "phase": "pre_open", "session_date": SESSION})
    write_json(tmp_path / "post_run_audit.json", {"decision": "GO", "phase": "post_run", "session_date": SESSION})
    write_json(tmp_path / "production.json", {"schema_version": 2, "decision": "READY_FOR_REAL_DAILY", "session_date": SESSION})
    write_json(tmp_path / "status.json", {"schema_version": 2, "decision": "DAY_COMPLETE", "session_date": SESSION})
    run_log = daily / "logs" / f"real_runner_{SESSION}_20260629T140000Z.log"
    write_text(run_log, "started\nfinished\n")
    write_json(
        daily / f"daily_run_manifest_{SESSION}.json",
        {
            "mode": "real",
            "session_date": SESSION,
            "inputs": {
                "run_log": {"path": str(run_log)},
                "live_deployment_artifact": {"path": "data/research/frozen/deployment.json"},
                "live_model_bundle": {"path": "data/research/frozen/model_bundle.joblib"},
            },
            "config": {"broker_max_submit_orders": 1, "max_broker_sync_failures": 3},
            "runtime_paths": {
                "readiness_root": str(tmp_path / "readiness_root"),
                "pretrade_root": str(tmp_path / "pretrade_root"),
                "launch_preview_root": str(tmp_path / "launch_preview_root"),
                "launch_refusal_root": str(tmp_path / "launch_refusal_root"),
                "preflight_root": str(tmp_path / "preflight_root"),
                "health_root": str(tmp_path / "health_root"),
                "ops_audit_root": str(tmp_path / "ops_root"),
                "production_root": str(tmp_path / "production_root"),
                "status_root": str(tmp_path / "status_root"),
                "evidence_root": str(tmp_path / "evidence_root"),
                "rerun_archive_root": str(tmp_path / "archives"),
                "launchd_out_root": str(tmp_path / "launchd"),
                "launchd_rendered_agent_dir": str(tmp_path / "launchd_rendered"),
                "launchd_installed_agent_dir": str(tmp_path / "LaunchAgents"),
                "launchd_env_file": str(tmp_path / "config" / "tqqq_real_launchd.env"),
                "kill_switch_path": str(tmp_path / "REAL_TRADING_DISABLED.json"),
            },
        },
    )
    write_json(daily / f"daily_futu_real_check_{SESSION}.json", {"passed": True, "session_date": SESSION})
    write_json(daily / f"daily_run_index_{SESSION}.json", {"status": "PASS", "session_date": SESSION})
    write_json(
        daily / f"real_daily_exit_summary_{SESSION}.json",
        {
            "decision": "CLEAN_EXIT",
            "session_date": SESSION,
            "first_failure": {},
            "status_summary": {key: 0 for key in EXIT_SUMMARY_STATUS_KEYS},
        },
    )
    write_json(
        daily / f"real_order_blotter_{SESSION}.json",
        {
            "summary": {
                "rows": 0,
                "mutation_rows": 0,
                "unscoped_mutation_rows": 0,
                "unattributed_mutation_rows": 0,
                "session_scoping_ok": True,
                "attribution_ok": True,
                "mutation_keys_unique": True,
            }
        },
    )
    write_json(daily / f"broker_local_reconciliation_{SESSION}.json", {"summary": {"rows": 0}})
    write_json(
        broker / f"futu_real_summary_{SESSION}.json",
        {
            "trd_env": "REAL",
            "uses_futu_simulate_only": False,
            "real_preflight": False,
            "real_mutation_enabled": True,
            "max_submit_orders": 1,
            "single_active_guard": True,
            "plan_rows": 0,
            "plan_eligible_rows": 0,
            "plan_blocked_by_max_submit_orders": 0,
        },
    )
    write_json(health / f"futu_real_broker_health_check_{SESSION}.json", {"passed": True, "session_date": SESSION})
    write_json(health / f"futu_real_summary_{SESSION}.json", {"trd_env": "REAL"})
    write_text(daily / f"daily_run_manifest_{SESSION}.md", "# manifest\n")
    write_text(tmp_path / "readiness.md", "# readiness\n")
    write_text(tmp_path / "launch_preview.md", "# launch preview\n")
    write_text(tmp_path / "pretrade_checklist.md", "# pretrade checklist\n")
    write_text(tmp_path / "pretrade_checklist_bundle_link.md", "# pretrade bundle link\n")
    write_text(tmp_path / "preflight.md", "# preflight\n")
    write_text(tmp_path / "pre_open_audit.md", "# pre-open audit\n")
    write_text(tmp_path / "post_run_audit.md", "# post-run audit\n")
    write_text(tmp_path / "production.md", "# production readiness\n")
    write_text(tmp_path / "status.md", "# operator status\n")
    write_text(daily / f"paper_report_{SESSION}.md", "# paper\n")
    write_text(daily / f"daily_futu_real_check_{SESSION}.md", "# check\n")
    write_text(daily / f"daily_run_index_{SESSION}.md", "# index\n")
    write_text(daily / f"real_daily_exit_summary_{SESSION}.md", "# exit summary\n")
    write_text(daily / f"real_order_blotter_{SESSION}.md", "# blotter\n")
    write_text(daily / f"broker_local_reconciliation_{SESSION}.md", "# reconciliation\n")
    write_text(broker / f"futu_real_report_{SESSION}.md", "# broker\n")
    write_text(health / f"futu_real_broker_health_check_{SESSION}.md", "# health check\n")
    write_text(health / f"futu_real_report_{SESSION}.md", "# health\n")
    write_json(daily / f"paper_summary_{SESSION}.json", {"daily_net": 0})
    write_json(daily / f"paper_state_{SESSION}.json", {"daily_net": 0})
    write_text(
        daily / f"calc_logs_{SESSION}.jsonl",
        json.dumps(
            {
                "type": "live_signal_engine_ready",
                "session_date": SESSION,
                "deployment_artifact": "data/research/frozen/deployment.json",
                "model_bundle": "data/research/frozen/model_bundle.joblib",
                "model_bundle_loaded": True,
                "threshold_source": "model_bundle",
                "thresholds": {"win": 0.5},
                "soft_fill_threshold": 0.5,
                "feature_columns": 76,
            },
            sort_keys=True,
        )
        + "\n",
    )
    write_text(
        daily / f"paper_events_{SESSION}.jsonl",
        json.dumps({"type": "runner_start", "time": "2026-06-29T13:30:00Z", "session_date": SESSION}, sort_keys=True)
        + "\n"
        + json.dumps({"type": "runner_stop", "time": "2026-06-29T20:00:00Z", "session_date": SESSION}, sort_keys=True)
        + "\n",
    )
    write_text(
        daily / f"broker_sync_events_{SESSION}.jsonl",
        json.dumps(
            {
                "time_utc": "2026-06-29T20:00:00Z",
                "session_date": SESSION,
                "label": "final",
                "status": "ok",
                "exit_status": 0,
                "detail": "executor_ok",
            },
            sort_keys=True,
        )
        + "\n",
    )
    for path in [
        daily / f"futu_sub_1m_bars_{SESSION}.csv",
        daily / f"live_signal_candidates_{SESSION}.csv",
        broker / f"futu_real_broker_orders_{SESSION}.csv",
        broker / f"futu_real_positions_{SESSION}.csv",
        broker / f"futu_real_accinfo_{SESSION}.csv",
        health / f"futu_real_broker_orders_{SESSION}.csv",
        health / f"futu_real_positions_{SESSION}.csv",
        health / f"futu_real_accinfo_{SESSION}.csv",
    ]:
        write_csv(path)
    write_required_order_csv(daily / f"paper_orders_{SESSION}.csv", "local_orders")
    write_required_order_csv(daily / f"paper_trades_{SESSION}.csv", "local_trades")
    write_required_order_csv(daily / f"real_order_blotter_{SESSION}.csv", "real_order_blotter_csv")
    write_required_order_csv(daily / f"broker_local_reconciliation_{SESSION}.csv", "reconciliation_csv")
    write_required_order_csv(broker / f"futu_real_plan_{SESSION}.csv", "broker_plan")
    write_required_order_csv(broker / f"futu_real_submit_results_{SESSION}.csv", "broker_submit_results")
    write_required_order_csv(broker / f"futu_real_cancel_results_{SESSION}.csv", "broker_cancel_results")
    write_required_order_csv(broker / f"futu_real_exit_decisions_{SESSION}.csv", "broker_exit_decisions")
    write_required_order_csv(broker / f"futu_real_exit_submit_results_{SESSION}.csv", "broker_exit_submit_results")
    write_required_order_csv(broker / "futu_real_local_ledger.csv", "broker_ledger")


def test_real_evidence_bundle_complete_when_all_required_files_and_reports_pass(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "COMPLETE"
    assert bundle["passed"] is True
    assert bundle["summary"]["missing_evidence"] == 0
    assert bundle["summary"]["failed_blockers"] == 0
    assert len(bundle["evidence"]["run_log"]["sha256"]) == 64
    assert bundle["evidence"]["readiness_report_md"]["required"] is True
    assert bundle["evidence"]["launch_preview_report"]["required"] is True
    assert bundle["evidence"]["preflight_check_report"]["required"] is True
    assert bundle["evidence"]["pre_open_ops_audit_report"]["required"] is True
    assert bundle["evidence"]["manifest_report"]["required"] is True
    assert bundle["evidence"]["manifest"]["manifest_summary"]["missing_runtime_path_fields"] == []
    assert bundle["evidence"]["manifest"]["manifest_summary"]["max_broker_sync_failures"] == 3
    assert bundle["evidence"]["daily_check_report"]["required"] is True
    assert bundle["evidence"]["daily_index_report"]["required"] is True
    assert bundle["evidence"]["pretrade_checklist"]["required"] is True
    assert bundle["evidence"]["pretrade_checklist_report"]["required"] is True
    assert bundle["evidence"]["pretrade_checklist_bundle_link"]["required"] is True
    assert bundle["evidence"]["pretrade_checklist_bundle_link_report"]["required"] is True
    assert len(bundle["evidence"]["pretrade_checklist"]["sha256"]) == 64
    assert len(bundle["evidence"]["real_order_blotter_csv"]["sha256"]) == 64
    assert bundle["evidence"]["real_order_blotter_report"]["required"] is True
    assert bundle["evidence"]["real_order_blotter_json"]["report_fields"]["summary_attribution_ok"] is True
    assert bundle["evidence"]["real_order_blotter_json"]["report_fields"]["summary_session_scoping_ok"] is True
    assert bundle["evidence"]["real_order_blotter_json"]["report_fields"]["summary_mutation_keys_unique"] is True
    assert bundle["evidence"]["reconciliation_report"]["required"] is True
    assert bundle["evidence"]["broker_plan"]["required"] is True
    assert bundle["evidence"]["broker_report"]["required"] is True
    assert bundle["evidence"]["local_orders"]["csv_missing_required_columns"] == []
    assert bundle["evidence"]["broker_submit_results"]["csv_missing_required_columns"] == []
    assert bundle["evidence"]["local_events"]["required"] is True
    assert bundle["evidence"]["local_events"]["local_event_summary"]["terminal_rows"] == 1
    assert bundle["evidence"]["broker_sync_events"]["broker_sync_summary"]["final_ok_rows"] == 1
    assert bundle["evidence"]["health_check_report"]["required"] is True
    assert bundle["evidence"]["health_report"]["required"] is True
    assert bundle["evidence"]["post_run_ops_audit_report"]["required"] is True
    assert bundle["evidence"]["production_readiness_report"]["required"] is True
    assert bundle["evidence"]["operator_status_report"]["required"] is True
    assert bundle["evidence"]["calc_logs"]["row_count"] == 1
    assert bundle["evidence"]["calc_logs"]["calc_log_summary"]["parse_error_rows"] == 0
    assert bundle["evidence"]["calc_logs"]["calc_log_summary"]["session_mismatch_rows"] == 0
    assert bundle["evidence"]["calc_logs"]["calc_log_summary"]["live_signal_engine_ready_rows"] == 1
    assert len(bundle["evidence"]["broker_orders"]["sha256"]) == 64
    assert bundle["evidence"]["exit_summary"]["exists"] is True
    assert bundle["evidence"]["exit_summary"]["required"] is True
    assert bundle["evidence"]["exit_summary_report"]["required"] is True
    assert bundle["evidence"]["exit_summary"]["exit_summary_status_summary"]["missing_required_status_keys"] == []
    assert len(bundle["evidence"]["exit_summary"]["sha256"]) == 64
    assert "rerun_archive_manifest" not in bundle["evidence"]


def test_real_evidence_bundle_needs_evidence_without_gate_review_reports(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    for path in [
        tmp_path / "readiness.md",
        tmp_path / "launch_preview.md",
        tmp_path / "preflight.md",
        tmp_path / "pre_open_audit.md",
        tmp_path / "post_run_audit.md",
        tmp_path / "production.md",
        tmp_path / "status.md",
        tmp_path / "health" / f"futu_real_broker_health_check_{SESSION}.md",
        tmp_path / "health" / f"futu_real_report_{SESSION}.md",
    ]:
        path.unlink()

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NEEDS_EVIDENCE"
    missing = {item["name"] for item in bundle["missing_evidence"]}
    assert "file_exists:readiness_report_md" in missing
    assert "file_exists:launch_preview_report" in missing
    assert "file_exists:preflight_check_report" in missing
    assert "file_exists:pre_open_ops_audit_report" in missing
    assert "file_exists:post_run_ops_audit_report" in missing
    assert "file_exists:production_readiness_report" in missing
    assert "file_exists:operator_status_report" in missing
    assert "file_exists:health_check_report" in missing
    assert "file_exists:health_report" in missing


def test_real_evidence_bundle_needs_evidence_without_exit_summary(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    (tmp_path / "daily" / f"real_daily_exit_summary_{SESSION}.json").unlink()

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NEEDS_EVIDENCE"
    missing = {item["name"] for item in bundle["missing_evidence"]}
    assert "file_exists:exit_summary" in missing


def test_real_evidence_bundle_no_go_when_exit_summary_is_failed(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_json(
        tmp_path / "daily" / f"real_daily_exit_summary_{SESSION}.json",
        {"decision": "FAILED_EXIT", "session_date": SESSION, "first_failure": {"name": "broker_sync"}},
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "report_expectation:exit_summary:decision" in blockers


def test_real_evidence_bundle_no_go_when_exit_summary_lacks_launcher_status_summary(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_json(
        tmp_path / "daily" / f"real_daily_exit_summary_{SESSION}.json",
        {"decision": "CLEAN_EXIT", "session_date": SESSION},
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "exit_summary_status_summary_complete" in blockers


def test_real_evidence_bundle_no_go_when_exit_summary_records_finalizer_failure(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_json(
        tmp_path / "daily" / f"real_daily_exit_summary_{SESSION}.json",
        {
            "decision": "CLEAN_EXIT",
            "session_date": SESSION,
            "first_failure": {},
            "status_summary": {
                **{key: 0 for key in EXIT_SUMMARY_STATUS_KEYS},
                "final_evidence_bundle": 2,
            },
        },
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "exit_summary_required_statuses_zero" in blockers


def test_real_evidence_bundle_indexes_optional_rerun_archive_manifest(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    archive_manifest = tmp_path / "archives" / SESSION / "rerun_archive_20260629T140000Z" / f"rerun_archive_manifest_{SESSION}.json"
    write_json(
        archive_manifest,
        {
            "decision": "ARCHIVED_EXISTING_OUTPUTS",
            "archive_dir": str(archive_manifest.parent),
            "entries": [{"source_key": "calc_logs"}, {"source_key": "local_orders"}],
        },
    )

    bundle = build_bundle(args_for(tmp_path))

    item = bundle["evidence"]["rerun_archive_manifest"]
    assert item["exists"] is True
    assert item["required"] is False
    assert len(item["sha256"]) == 64
    assert item["archive_decision"] == "ARCHIVED_EXISTING_OUTPUTS"
    assert item["archive_entry_count"] == 2
    assert bundle["decision"] == "COMPLETE"


def test_real_evidence_bundle_indexes_required_pretrade_checklist(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)

    bundle = build_bundle(args_for(tmp_path))

    item = bundle["evidence"]["pretrade_checklist"]
    assert item["exists"] is True
    assert item["required"] is True
    assert len(item["sha256"]) == 64
    assert item["report_fields"]["schema_version"] == 1
    assert item["report_fields"]["broker_calls_executed"] is False
    assert bundle["evidence"]["pretrade_checklist_report"]["exists"] is True
    assert bundle["evidence"]["pretrade_checklist_report"]["required"] is True
    assert bundle["decision"] == "COMPLETE"


def test_real_evidence_bundle_indexes_required_pretrade_checklist_bundle_link(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)

    bundle = build_bundle(args_for(tmp_path))

    item = bundle["evidence"]["pretrade_checklist_bundle_link"]
    assert item["exists"] is True
    assert item["required"] is True
    assert len(item["sha256"]) == 64
    assert item["report_fields"]["schema_version"] == 1
    assert item["report_fields"]["hash_matches"] is True
    assert bundle["evidence"]["pretrade_checklist_bundle_link_report"]["exists"] is True
    assert bundle["evidence"]["pretrade_checklist_bundle_link_report"]["required"] is True
    assert bundle["decision"] == "COMPLETE"


def test_real_evidence_bundle_needs_evidence_without_pretrade_checklist(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    (tmp_path / "pretrade_checklist.json").unlink()

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NEEDS_EVIDENCE"
    missing = {item["name"] for item in bundle["missing_evidence"]}
    assert "file_exists:pretrade_checklist" in missing
    assert any(f"run_tqqq_real_pretrade_checklist.py --session-date {SESSION}" in action for action in bundle["next_actions"])


def test_real_evidence_bundle_no_go_when_order_blotter_attribution_fails(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_json(
        tmp_path / "daily" / f"real_order_blotter_{SESSION}.json",
        {
            "summary": {
                "rows": 0,
                "mutation_rows": 1,
                "unscoped_mutation_rows": 1,
                "unattributed_mutation_rows": 1,
                "session_scoping_ok": False,
                "attribution_ok": False,
                "mutation_keys_unique": False,
            }
        },
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "real_order_blotter:summary_session_scoping_ok" in blockers
    assert "real_order_blotter:summary_attribution_ok" in blockers
    assert "real_order_blotter:summary_mutation_keys_unique" in blockers
    assert "real_order_blotter:summary_unscoped_mutation_rows" in blockers
    assert "real_order_blotter:summary_unattributed_mutation_rows" in blockers


def test_real_evidence_bundle_no_go_when_order_csv_schema_is_missing_attribution_columns(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_csv(tmp_path / "daily" / f"paper_orders_{SESSION}.csv", "status\n")
    write_csv(tmp_path / "daily" / "broker_real" / f"futu_real_submit_results_{SESSION}.csv", "action,ret\n")

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "order_record_csv_schema:local_orders" in blockers
    assert "order_record_csv_schema:broker_submit_results" in blockers


def test_real_evidence_bundle_no_go_when_broker_mutation_records_lack_replay_fields(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    broker = tmp_path / "daily" / "broker_real"
    write_csv(
        broker / f"futu_real_exit_submit_results_{SESSION}.csv",
        "exec_order_key,remark,action,ret\n",
    )
    write_csv(
        broker / "futu_real_local_ledger.csv",
        "exec_order_key,remark,action,ret\n",
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "order_record_csv_schema:broker_exit_submit_results" in blockers
    assert "order_record_csv_schema:broker_ledger" in blockers


def test_real_evidence_bundle_no_go_when_broker_mutation_records_have_blank_replay_values(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    broker = tmp_path / "daily" / "broker_real"
    write_csv(
        broker / f"futu_real_submit_results_{SESSION}.csv",
        "submitted_at_utc,exec_order_key,session_date,remark,code,side,qty,price,action,ret\n"
        f"2026-06-29T14:00:00+00:00,20260629_001,{SESSION},nugget_tqqq_pct0088:20260629_001,US.TQQQ,,100,42.00,place_order,0\n",
    )
    write_csv(
        broker / "futu_real_local_ledger.csv",
        "submitted_at_utc,exec_order_key,session_date,remark,code,side,qty,price,action,ret\n"
        f"2026-06-29T14:00:00+00:00,20260629_001,{SESSION},nugget_tqqq_pct0088:20260629_001,US.TQQQ,,100,42.00,place_order,0\n",
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "order_record_csv_required_values:broker_submit_results" in blockers
    assert "order_record_csv_required_values:broker_ledger" in blockers
    submit_summary = bundle["evidence"]["broker_submit_results"]["csv_missing_required_value_summary"]
    assert submit_summary["rows_with_missing_required_values"] == 1
    assert submit_summary["samples"][0]["missing"] == ["side"]


def test_real_evidence_bundle_needs_evidence_without_order_review_reports(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    (tmp_path / "daily" / f"real_order_blotter_{SESSION}.md").unlink()
    (tmp_path / "daily" / f"broker_local_reconciliation_{SESSION}.md").unlink()

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NEEDS_EVIDENCE"
    missing = {item["name"] for item in bundle["missing_evidence"]}
    assert "file_exists:real_order_blotter_report" in missing
    assert "file_exists:reconciliation_report" in missing


def test_real_evidence_bundle_needs_evidence_without_broker_plan_and_report(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    broker = tmp_path / "daily" / "broker_real"
    (broker / f"futu_real_plan_{SESSION}.csv").unlink()
    (broker / f"futu_real_report_{SESSION}.md").unlink()

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NEEDS_EVIDENCE"
    missing = {item["name"] for item in bundle["missing_evidence"]}
    assert "file_exists:broker_plan" in missing
    assert "file_exists:broker_report" in missing


def test_real_evidence_bundle_needs_evidence_without_daily_review_reports(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    daily = tmp_path / "daily"
    (daily / f"daily_run_manifest_{SESSION}.md").unlink()
    (daily / f"daily_futu_real_check_{SESSION}.md").unlink()
    (daily / f"daily_run_index_{SESSION}.md").unlink()

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NEEDS_EVIDENCE"
    missing = {item["name"] for item in bundle["missing_evidence"]}
    assert "file_exists:manifest_report" in missing
    assert "file_exists:daily_check_report" in missing
    assert "file_exists:daily_index_report" in missing


def test_real_evidence_bundle_no_go_when_order_blotter_csv_rows_do_not_match_summary(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_json(
        tmp_path / "daily" / f"real_order_blotter_{SESSION}.json",
        {
            "summary": {
                "rows": 2,
                "mutation_rows": 0,
                "unscoped_mutation_rows": 0,
                "unattributed_mutation_rows": 0,
                "session_scoping_ok": True,
                "attribution_ok": True,
                "mutation_keys_unique": True,
            }
        },
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "real_order_blotter:csv_rows_match_summary" in blockers


def test_real_evidence_bundle_no_go_when_calc_logs_lack_ready_event(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_text(
        tmp_path / "daily" / f"calc_logs_{SESSION}.jsonl",
        json.dumps({"type": "signal_scan_no_raw_candidates", "session_date": SESSION}) + "\n",
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "calc_logs_live_signal_engine_ready_present" in blockers
    assert "calc_logs_ready_audit_fields_present" in blockers
    assert "calc_logs_model_bundle_loaded" in blockers


def test_real_evidence_bundle_no_go_when_calc_logs_are_not_session_scoped(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_text(
        tmp_path / "daily" / f"calc_logs_{SESSION}.jsonl",
        json.dumps(
            {
                "type": "live_signal_engine_ready",
                "session_date": "2026-06-28",
                "deployment_artifact": "data/research/frozen/deployment.json",
                "model_bundle": "data/research/frozen/model_bundle.joblib",
                "model_bundle_loaded": True,
                "threshold_source": "model_bundle",
                "thresholds": {"win": 0.5},
                "soft_fill_threshold": 0.5,
                "feature_columns": 76,
            },
            sort_keys=True,
        )
        + "\n",
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "calc_logs_events_session_scoped" in blockers


def test_real_evidence_bundle_no_go_when_calc_logs_have_parse_errors(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    calc_logs = tmp_path / "daily" / f"calc_logs_{SESSION}.jsonl"
    calc_logs.write_text(calc_logs.read_text(encoding="utf-8") + "[]\n", encoding="utf-8")

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "calc_logs_parse_ok" in blockers


def test_real_evidence_bundle_no_go_when_calc_ready_model_does_not_match_manifest(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    calc_logs = tmp_path / "daily" / f"calc_logs_{SESSION}.jsonl"
    ready = json.loads(calc_logs.read_text(encoding="utf-8").splitlines()[0])
    ready["model_bundle"] = "data/research/other/model_bundle.joblib"
    calc_logs.write_text(json.dumps(ready, sort_keys=True) + "\n", encoding="utf-8")

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "calc_logs_ready_model_bundle_matches_manifest" in blockers
    assert bundle["evidence"]["calc_logs"]["calc_log_summary"]["latest_ready_model_bundle"] == (
        "data/research/other/model_bundle.joblib"
    )


def test_real_evidence_bundle_no_go_when_manifest_lacks_runtime_paths(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    manifest = tmp_path / "daily" / f"daily_run_manifest_{SESSION}.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["runtime_paths"] = {}
    write_json(manifest, payload)

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "manifest_runtime_paths_present" in blockers


def test_real_evidence_bundle_no_go_when_manifest_lacks_broker_sync_fuse(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    manifest = tmp_path / "daily" / f"daily_run_manifest_{SESSION}.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["config"] = {}
    write_json(manifest, payload)

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "manifest_max_broker_sync_failures_present" in blockers
    assert "manifest_broker_max_submit_orders_positive" in blockers


def test_real_evidence_bundle_no_go_when_manifest_has_uncapped_entry_submits(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    manifest = tmp_path / "daily" / f"daily_run_manifest_{SESSION}.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["config"]["broker_max_submit_orders"] = 0
    write_json(manifest, payload)

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "manifest_broker_max_submit_orders_positive" in blockers


def test_real_evidence_bundle_no_go_when_broker_summary_has_uncapped_entry_submits(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    broker_summary = tmp_path / "daily" / "broker_real" / f"futu_real_summary_{SESSION}.json"
    payload = json.loads(broker_summary.read_text(encoding="utf-8"))
    payload["max_submit_orders"] = 0
    write_json(broker_summary, payload)

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "broker_summary_max_submit_orders_positive" in blockers


def test_real_evidence_bundle_no_go_when_broker_summary_disables_single_active_guard(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    broker_summary = tmp_path / "daily" / "broker_real" / f"futu_real_summary_{SESSION}.json"
    payload = json.loads(broker_summary.read_text(encoding="utf-8"))
    payload["single_active_guard"] = False
    write_json(broker_summary, payload)

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "broker_summary_single_active_guard_enabled" in blockers


def test_real_evidence_bundle_no_go_when_local_events_have_parse_errors(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    events = tmp_path / "daily" / f"paper_events_{SESSION}.jsonl"
    events.write_text(events.read_text(encoding="utf-8") + "[]\n", encoding="utf-8")

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "local_events_parse_ok" in blockers


def test_real_evidence_bundle_no_go_when_local_events_are_not_session_scoped(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_text(
        tmp_path / "daily" / f"paper_events_{SESSION}.jsonl",
        json.dumps({"type": "runner_start", "session_date": "2026-06-28"}, sort_keys=True)
        + "\n"
        + json.dumps({"type": "runner_stop", "session_date": SESSION}, sort_keys=True)
        + "\n",
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "local_events_session_scoped" in blockers


def test_real_evidence_bundle_no_go_when_local_events_lack_terminal_lifecycle_event(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_text(
        tmp_path / "daily" / f"paper_events_{SESSION}.jsonl",
        json.dumps({"type": "runner_start", "session_date": SESSION}, sort_keys=True) + "\n",
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "local_events_lifecycle_terminal_present" in blockers


def test_real_evidence_bundle_no_go_when_broker_sync_events_have_parse_errors(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    sync_events = tmp_path / "daily" / f"broker_sync_events_{SESSION}.jsonl"
    sync_events.write_text(sync_events.read_text(encoding="utf-8") + "[]\n", encoding="utf-8")

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "broker_sync_events_parse_ok" in blockers


def test_real_evidence_bundle_no_go_when_broker_sync_events_fail_or_lack_final_ok(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_text(
        tmp_path / "daily" / f"broker_sync_events_{SESSION}.jsonl",
        json.dumps(
            {
                "time_utc": "2026-06-29T20:00:00Z",
                "session_date": SESSION,
                "label": "final",
                "status": "failed",
                "exit_status": 1,
                "detail": "executor_failed",
            },
            sort_keys=True,
        )
        + "\n",
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "broker_sync_events_no_failures" in blockers
    assert "broker_sync_events_final_ok_present" in blockers


def test_real_evidence_bundle_no_go_when_broker_sync_events_are_not_session_scoped(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_text(
        tmp_path / "daily" / f"broker_sync_events_{SESSION}.jsonl",
        json.dumps(
            {
                "time_utc": "2026-06-29T20:00:00Z",
                "session_date": "2026-06-28",
                "label": "final",
                "status": "ok",
                "exit_status": 0,
                "detail": "executor_ok",
            },
            sort_keys=True,
        )
        + "\n",
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "broker_sync_events_session_scoped" in blockers


def test_real_evidence_bundle_no_go_when_pretrade_checklist_touched_broker(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_json(
        tmp_path / "pretrade_checklist.json",
        {
            "schema_version": 1,
            "decision": "READY_FOR_BROKER_PREFLIGHT",
            "passed": True,
            "broker_calls_executed": True,
        },
    )

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "pretrade_checklist_no_broker_calls" in blockers


def test_real_evidence_bundle_indexes_optional_daily_launch_refusal(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_json(
        tmp_path / "launch_refusal.json",
        {
            "passed": False,
            "mode": "real",
            "session_date": SESSION,
            "refusal": {
                "broker_calls_executed": False,
                "kind": "daily_launch",
                "reason_code": "missing_real_daily_enabled_gate",
            },
            "summary": {"refused_before_broker_call": True},
        },
    )
    write_text(tmp_path / "launch_refusal.md", "# launch refusal\n")

    bundle = build_bundle(args_for(tmp_path))

    item = bundle["evidence"]["daily_launch_refusal"]
    assert item["exists"] is True
    assert item["required"] is False
    assert len(item["sha256"]) == 64
    assert item["report_fields"]["mode"] == "real"
    assert item["report_fields"]["refusal_reason_code"] == "missing_real_daily_enabled_gate"
    assert item["report_fields"]["refusal_broker_calls_executed"] is False
    assert item["report_fields"]["refused_before_broker_call"] is True
    assert bundle["evidence"]["daily_launch_refusal_report"]["exists"] is True
    assert bundle["decision"] == "COMPLETE"
    markdown = render_markdown(bundle)
    assert "## Diagnostic Refusals" in markdown
    assert "daily_launch_refusal" in markdown
    assert "reason_code=`missing_real_daily_enabled_gate`" in markdown
    assert "broker_calls_executed=`False`" in markdown
    assert "refused_before_broker_call=`True`" in markdown


def test_real_evidence_bundle_indexes_optional_launchd_tick_events(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    launchd = tmp_path / "launchd"
    write_text(
        launchd / f"real_launchd_tick_events_{SESSION}.jsonl",
        '{"event":"launchd_disabled","decision":"SKIP","session_date":"' + SESSION + '"}\n',
    )
    write_json(
        launchd / f"real_launchd_tick_latest_{SESSION}.json",
        {"event": "launchd_disabled", "decision": "SKIP", "session_date": SESSION},
    )
    write_text(launchd / f"real_launchd_tick_latest_{SESSION}.md", "# latest tick\n")

    bundle = build_bundle(args_for(tmp_path))

    events = bundle["evidence"]["launchd_tick_events"]
    assert events["exists"] is True
    assert events["required"] is False
    assert events["row_count"] == 1
    assert len(events["sha256"]) == 64
    assert bundle["evidence"]["launchd_tick_latest"]["report_fields"]["session_date"] == SESSION
    assert bundle["evidence"]["launchd_tick_latest_report"]["exists"] is True
    assert bundle["decision"] == "COMPLETE"


def write_emergency_fixture(tmp_path: Path, *, passed: bool = True) -> Path:
    run_dir = tmp_path / "emergency" / SESSION / "20260629T150000Z"
    write_text(run_dir / "logs" / f"real_emergency_stop_{SESSION}_20260629T150000Z.log", "started\nfinished\n")
    write_json(run_dir / f"real_emergency_stop_check_{SESSION}.json", {"passed": passed, "session_date": SESSION})
    write_text(run_dir / f"real_emergency_stop_check_{SESSION}.md", "# emergency check\n")
    write_json(run_dir / f"futu_real_summary_{SESSION}.json", {"trd_env": "REAL", "session_date": SESSION})
    write_text(run_dir / f"futu_real_report_{SESSION}.md", "# emergency\n")
    for path in [
        run_dir / f"futu_real_broker_orders_{SESSION}.csv",
        run_dir / f"futu_real_positions_{SESSION}.csv",
        run_dir / f"futu_real_accinfo_{SESSION}.csv",
    ]:
        write_csv(path)
    write_csv(
        run_dir / f"futu_real_cancel_results_{SESSION}.csv",
        "session_date,remark,exec_order_key,action,ret\n"
        f"{SESSION},nugget_tqqq_pct0088:20260629_001,20260629_001,cancel_order,0\n",
    )
    write_csv(
        run_dir / "futu_real_local_ledger.csv",
        "session_date,remark,exec_order_key,action,ret\n"
        f"{SESSION},nugget_tqqq_pct0088:20260629_001,20260629_001,cancel_order,0\n",
    )
    return run_dir


def test_real_evidence_bundle_indexes_optional_emergency_stop_run(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    run_dir = write_emergency_fixture(tmp_path)

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "COMPLETE"
    assert bundle["emergency_out_dir"] == str(run_dir)
    check = bundle["evidence"]["emergency_stop_check"]
    assert check["exists"] is True
    assert check["required"] is False
    assert len(check["sha256"]) == 64
    assert check["report_fields"]["passed"] is True
    assert bundle["evidence"]["emergency_stop_run_log"]["exists"] is True
    assert bundle["evidence"]["emergency_stop_cancel_results"]["row_count"] == 1
    assert bundle["evidence"]["emergency_stop_ledger"]["row_count"] == 1
    markdown = render_markdown(bundle)
    assert "emergency_stop_check" in markdown
    assert "emergency_stop_cancel_results" in markdown


def test_real_evidence_bundle_no_go_when_optional_emergency_stop_check_fails(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_emergency_fixture(tmp_path, passed=False)

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "report_expectation:emergency_stop_check:passed" in blockers


def test_real_evidence_bundle_needs_evidence_when_required_files_are_missing(tmp_path: Path) -> None:
    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NEEDS_EVIDENCE"
    missing = {item["name"] for item in bundle["missing_evidence"]}
    assert "file_exists:readiness_report" in missing
    assert "file_exists:calc_logs" in missing
    assert "file_exists:broker_orders" in missing


def test_real_evidence_bundle_falls_back_to_latest_runner_log_without_manifest(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    write_text(daily / "logs" / f"real_runner_{SESSION}_20260629T140000Z.log", "started\n")

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NEEDS_EVIDENCE"
    assert bundle["evidence"]["run_log"]["exists"] is True
    assert len(bundle["evidence"]["run_log"]["sha256"]) == 64


def test_real_evidence_bundle_no_go_when_report_expectation_fails(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_json(tmp_path / "readiness.json", {"passed": False, "mode": "real", "session_date": SESSION})

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "report_expectation:readiness_report:passed" in blockers


def test_real_evidence_bundle_no_go_when_operator_status_schema_is_stale(tmp_path: Path) -> None:
    write_complete_fixture(tmp_path)
    write_json(tmp_path / "status.json", {"decision": "DAY_COMPLETE", "session_date": SESSION})

    bundle = build_bundle(args_for(tmp_path))

    assert bundle["decision"] == "NO_GO"
    blockers = {item["name"] for item in bundle["blockers"]}
    assert "report_schema_version:operator_status" in blockers
