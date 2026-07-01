from __future__ import annotations

import argparse
import json
import os
import plistlib
from pathlib import Path

from scripts.archive_tqqq_real_daily_evidence_bundle import REQUIRED_FILE_KEYS
from scripts.audit_tqqq_real_production_readiness import (
    HUMAN_REVIEW_REQUIRED_EVIDENCE_KEYS,
    build_audit,
    missing_required_human_review_report_keys,
)
from scripts.manage_tqqq_real_launchd_agent import build_plist


SESSION = "2026-06-29"
SHA = "b" * 64


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_launchd_env(
    path: Path,
    *,
    enabled: bool = True,
    complete_gates: bool = True,
    broker_max_submit_orders: int | None = 1,
) -> None:
    lines = [f"export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED={0 if enabled else 1}"]
    if complete_gates:
        lines.extend(
            [
                "export NUGGET_TQQQ_REAL_DAILY_ENABLED=1",
                "export NUGGET_ALLOW_REAL_TRADING=1",
                "export NUGGET_REAL_TRADING_CONFIRMATION=I_ACCEPT_REAL_TQQQ_TRADING",
                "export FUTU_ACC_ID=12345",
            ]
        )
    if broker_max_submit_orders is not None:
        lines.append(f"export BROKER_MAX_SUBMIT_ORDERS={broker_max_submit_orders}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o600)


def write_launchd_plist(agent_dir: Path, env_file: Path) -> None:
    plist = build_plist(
        label="com.nugget.tqqq.real-daily",
        env_file=env_file,
        log_dir=agent_dir / "logs",
        interval_seconds=300,
    )
    agent_dir.mkdir(parents=True, exist_ok=True)
    with (agent_dir / "com.nugget.tqqq.real-daily.plist").open("wb") as handle:
        plistlib.dump(plist, handle)


def args_for(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        session_date=SESSION,
        out_root=tmp_path / "prod_root",
        out_dir=tmp_path / "prod",
        readiness_report=tmp_path / "readiness.json",
        pretrade_checklist=tmp_path / "pretrade_checklist.json",
        preflight_report=tmp_path / "preflight.json",
        health_report=tmp_path / "health.json",
        pre_open_audit=tmp_path / "pre_open_audit.json",
        post_run_audit=tmp_path / "post_run_audit.json",
        daily_index=tmp_path / "daily_index.json",
        lock_dir=tmp_path / ".real_daily_run.lock",
        kill_switch_path=tmp_path / "REAL_TRADING_DISABLED.json",
        launchd_agent_dir=tmp_path / "launchd_agents",
        launchd_env_file=tmp_path / "config" / "tqqq_real_launchd.env",
        launchd_out_root=tmp_path / "launchd_events",
        allow_active_lock_pid=0,
    )


def write_all_dynamic_evidence(tmp_path: Path, *, readiness_passed: bool = True, health_acc_id: int = 12345) -> None:
    write_json(
        tmp_path / "readiness.json",
        {"mode": "real", "passed": readiness_passed, "checks": {}},
    )
    write_json(
        tmp_path / "pretrade_checklist.json",
        {
            "schema_version": 1,
            "decision": "READY_FOR_BROKER_PREFLIGHT",
            "passed": True,
            "broker_calls_executed": False,
        },
    )
    write_json(
        tmp_path / "preflight.json",
        {"passed": True, "summary": {"account": {"acc_id": 12345, "security_firm": "FUTUSECURITIES"}}},
    )
    write_json(
        tmp_path / "health.json",
        {
            "broker_prefix": "futu_real",
            "require_flat": True,
            "passed": True,
            "summary": {"account": {"acc_id": health_acc_id, "security_firm": "FUTUSECURITIES"}},
        },
    )
    write_json(tmp_path / "pre_open_audit.json", {"decision": "GO"})
    write_json(tmp_path / "post_run_audit.json", {"decision": "GO"})
    write_json(
        tmp_path / "daily_index.json",
        {
            "status": "PASS",
            "failed_index_checks": [],
            "counts": {"calc_log_rows": 3},
            "files": {
                "run_log": {"exists": True, "sha256": SHA},
                "calc_logs": {"exists": True, "sha256": SHA},
                "local_orders": {"exists": True, "sha256": SHA},
                "real_order_blotter_csv": {"exists": True, "sha256": SHA},
                "real_order_blotter_json": {"exists": True, "sha256": SHA},
                "broker_orders": {"exists": True, "sha256": SHA},
                "broker_submit_results": {"exists": True, "sha256": SHA},
                "broker_exit_submit_results": {"exists": True, "sha256": SHA},
            },
            "broker_summary": {"account": {"acc_id": 12345, "security_firm": "FUTUSECURITIES"}},
        },
    )


def test_real_production_readiness_ready_when_static_and_dynamic_evidence_pass(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)

    report = build_audit(args_for(tmp_path))

    assert report["schema_version"] == 2
    assert report["decision"] == "READY_FOR_REAL_DAILY"
    assert report["summary"]["failed_blockers"] == 0
    assert report["summary"]["missing_evidence"] == 0
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["real_preflight_launcher_explicit_account_gate"]["status"] == "pass"
    assert checks["real_health_launcher_expected_account_gate"]["status"] == "pass"
    assert checks["real_emergency_stop_launcher_expected_account_gate"]["status"] == "pass"
    assert checks["real_launcher_broker_sync_failure_fuse"]["status"] == "pass"
    assert checks["real_launcher_entry_submit_cap_gate"]["status"] == "pass"
    assert checks["real_launch_preview_entry_submit_cap_gate"]["status"] == "pass"
    assert checks["real_pretrade_checklist_exists"]["status"] == "pass"
    assert checks["real_pretrade_checklist_passed"]["status"] == "pass"
    assert checks["real_pretrade_checklist_no_broker_calls"]["status"] == "pass"
    assert checks["manual_mentions:MAX_BROKER_SYNC_FAILURES"]["status"] == "pass"
    assert checks["manual_mentions:BROKER_MAX_SUBMIT_ORDERS"]["status"] == "pass"
    assert checks["manual_mentions:uncapped entry submit"]["status"] == "pass"
    assert checks["static_file:real_launch_preview"]["status"] == "pass"
    assert checks["static_file:real_kill_switch"]["status"] == "pass"
    assert checks["manual_mentions:check_tqqq_real_kill_switch.py"]["status"] == "pass"
    assert checks["manual_mentions:REAL_TRADING_DISABLED.json"]["status"] == "pass"
    assert checks["static_file:live_feature_builder_parity_audit"]["status"] == "pass"
    assert checks["manual_mentions:audit_tqqq_live_feature_builder_parity.py"]["status"] == "pass"
    assert checks["manual_mentions:live_feature_builder_parity_2026-06-05"]["status"] == "pass"
    assert checks["manual_mentions:key_diff_rows=0"]["status"] == "pass"
    assert checks["manual_mentions:--require-live-feature-parity-pass"]["status"] == "pass"
    assert checks["manual_mentions:NUGGET_TQQQ_ALLOW_UNVALIDATED_LIVE_FEATURE_BUILDER"]["status"] == "pass"
    assert checks["static_file:futu_history_bundle_fetcher"]["status"] == "pass"
    assert checks["static_file:futu_training_data_quality_audit"]["status"] == "pass"
    assert checks["static_file:futu_history_module"]["status"] == "pass"
    assert checks["manual_mentions:fetch_tqqq_futu_1m_bundle.py"]["status"] == "pass"
    assert checks["manual_mentions:audit_tqqq_futu_training_data_quality.py"]["status"] == "pass"
    assert checks["manual_mentions:tqqq_1m_730d_futu.csv"]["status"] == "pass"
    assert checks["manual_mentions:futu_training_data_quality.json"]["status"] == "pass"
    assert checks["manual_mentions:futu_training_session_coverage.csv"]["status"] == "pass"
    assert checks["manual_mentions:04:00-20:00"]["status"] == "pass"
    assert checks["static_file:real_completed_run_guard"]["status"] == "pass"
    assert checks["static_file:real_partial_outputs_guard"]["status"] == "pass"
    assert checks["static_file:real_rerun_archive"]["status"] == "pass"
    assert checks["manual_mentions:preview_tqqq_real_daily_launch.py"]["status"] == "pass"
    assert checks["manual_mentions:real_launch_preview_YYYY-MM-DD"]["status"] == "pass"
    assert checks["static_file:real_evidence_bundle"]["status"] == "pass"
    assert checks["manual_mentions:archive_tqqq_real_daily_evidence_bundle.py"]["status"] == "pass"
    assert checks["manual_mentions:real_evidence_bundle_YYYY-MM-DD"]["status"] == "pass"
    assert checks["real_evidence_bundle_required_human_review_reports"]["status"] == "pass"
    assert checks["manual_mentions:archive_tqqq_real_rerun_outputs.py"]["status"] == "pass"
    assert checks["manual_mentions:tqqq_real_rerun_archives"]["status"] == "pass"
    assert checks["manual_mentions:rerun_archive_manifest_YYYY-MM-DD"]["status"] == "pass"
    assert checks["manual_mentions:NUGGET_TQQQ_REAL_ALLOW_NON_TODAY_SESSION"]["status"] == "pass"
    assert checks["real_manual_entry_session_date_guards"]["status"] == "pass"
    assert checks["static_file:real_daily_exit_summary"]["status"] == "pass"
    assert checks["manual_mentions:write_tqqq_real_daily_exit_summary.py"]["status"] == "pass"
    assert checks["manual_mentions:real_daily_exit_summary_YYYY-MM-DD"]["status"] == "pass"
    assert checks["manual_mentions:final_index_status"]["status"] == "pass"
    assert checks["manual_mentions:final_evidence_bundle_status"]["status"] == "pass"
    assert checks["manual_mentions:terminal index"]["status"] == "pass"
    assert checks["manual_mentions:terminal evidence bundle"]["status"] == "pass"
    assert checks["static_file:real_env_file_permissions_checker"]["status"] == "pass"
    assert checks["manual_mentions:check_tqqq_real_env_file_permissions.py"]["status"] == "pass"
    assert checks["static_file:real_launchd_status_checker"]["status"] == "pass"
    assert checks["manual_mentions:check_tqqq_real_launchd_status.py"]["status"] == "pass"
    assert checks["static_file:real_launchd_tick_event_recorder"]["status"] == "pass"
    assert checks["manual_mentions:record_tqqq_real_launchd_tick_event.py"]["status"] == "pass"
    assert checks["static_file:real_launchd_tick_event_checker"]["status"] == "pass"
    assert checks["manual_mentions:check_tqqq_real_launchd_tick_events.py"]["status"] == "pass"
    assert checks["manual_mentions:real_launchd_tick_events_YYYY-MM-DD"]["status"] == "pass"
    assert checks["real_launchd_tick_market_calendar_guard"]["status"] == "pass"
    assert checks["static_file:us_market_calendar_override_example"]["status"] == "pass"
    assert checks["manual_mentions:tqqq_us_market_calendar_overrides.json"]["status"] == "pass"
    assert checks["manual_mentions:--require-flat"]["status"] == "pass"
    assert checks["manual_mentions:NUGGET_TQQQ_REAL_HEALTH_REQUIRE_FLAT"]["status"] == "pass"
    assert checks["manual_mentions:no_tqqq_position_when_flat_required"]["status"] == "pass"
    assert checks["manual_mentions:no_tqqq_open_orders_when_flat_required"]["status"] == "pass"
    assert checks["real_health_require_flat"]["status"] == "pass"
    assert checks["real_launcher_single_instance_lock"]["status"] == "pass"


def test_real_production_readiness_needs_evidence_when_dynamic_reports_are_missing(tmp_path: Path) -> None:
    report = build_audit(args_for(tmp_path))

    assert report["decision"] == "NEEDS_EVIDENCE"
    missing_names = {item["name"] for item in report["missing_evidence"]}
    assert "real_readiness_exists" in missing_names
    assert "real_pretrade_checklist_exists" in missing_names
    assert "real_preflight_exists" in missing_names
    assert "real_health_exists" in missing_names
    assert "daily_index_exists" in missing_names
    assert all("${SESSION_DATE}" not in action for action in report["next_actions"])
    assert any(SESSION in action for action in report["next_actions"])
    assert (
        f".venv/bin/python scripts/check_tqqq_live_readiness.py --session-date {SESSION} --mode real"
        in report["next_actions"]
    )
    assert f".venv/bin/python scripts/run_tqqq_real_pretrade_checklist.py --session-date {SESSION}" in report["next_actions"]


def test_real_production_readiness_no_go_when_daily_index_evidence_checks_failed(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    daily_index = tmp_path / "daily_index.json"
    payload = json.loads(daily_index.read_text(encoding="utf-8"))
    payload["failed_index_checks"] = [
        {"check": "index_calc_model_bundle_matches_manifest", "detail": "calc=/tmp/a manifest=/tmp/b"}
    ]
    write_json(daily_index, payload)

    report = build_audit(args_for(tmp_path))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "daily_index_failed_index_checks_empty" in blocker_names


def test_real_production_readiness_reports_launchd_tick_events_as_optional_visibility(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)

    report = build_audit(args_for(tmp_path))
    checks = {item["name"]: item for item in report["checks"]}

    assert report["decision"] == "READY_FOR_REAL_DAILY"
    assert checks["real_launchd_tick_events_seen"]["required"] is False
    assert checks["real_launchd_tick_events_seen"]["status"] == "missing"
    assert checks["real_launchd_status"]["required"] is False
    assert checks["real_launchd_status"]["status"] == "missing"


def test_real_production_readiness_needs_launchd_plist_when_launchd_env_is_enabled(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    args = args_for(tmp_path)
    write_launchd_env(args.launchd_env_file, enabled=True, complete_gates=True)

    report = build_audit(args)

    assert report["decision"] == "NEEDS_EVIDENCE"
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["real_launchd_env_ready_when_enabled"]["status"] == "pass"
    assert checks["real_launchd_installed_when_enabled"]["status"] == "missing"
    missing_names = {item["name"] for item in report["missing_evidence"]}
    assert "real_launchd_installed_when_enabled" in missing_names


def test_real_production_readiness_no_go_when_launchd_env_enabled_without_real_gates(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    args = args_for(tmp_path)
    write_launchd_env(args.launchd_env_file, enabled=True, complete_gates=False)
    write_launchd_plist(args.launchd_agent_dir, args.launchd_env_file)

    report = build_audit(args)

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "real_launchd_env_ready_when_enabled" in blocker_names


def test_real_production_readiness_no_go_when_launchd_env_has_uncapped_entry_submits(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    args = args_for(tmp_path)
    write_launchd_env(args.launchd_env_file, enabled=True, complete_gates=True, broker_max_submit_orders=0)
    write_launchd_plist(args.launchd_agent_dir, args.launchd_env_file)

    report = build_audit(args)

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "real_launchd_env_ready_when_enabled" in blocker_names
    checks = {item["name"]: item for item in report["checks"]}
    assert "BROKER_MAX_SUBMIT_ORDERS" in checks["real_launchd_env_ready_when_enabled"]["detail"]


def test_real_production_readiness_ready_when_enabled_launchd_status_is_safe(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    args = args_for(tmp_path)
    write_launchd_env(args.launchd_env_file, enabled=True, complete_gates=True)
    write_launchd_plist(args.launchd_agent_dir, args.launchd_env_file)

    report = build_audit(args)

    assert report["decision"] == "READY_FOR_REAL_DAILY"
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["real_launchd_status"]["status"] == "pass"
    assert checks["real_launchd_env_ready_when_enabled"]["status"] == "pass"
    assert checks["real_launchd_installed_when_enabled"]["status"] == "pass"


def test_real_production_readiness_no_go_on_failed_real_readiness(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path, readiness_passed=False)

    report = build_audit(args_for(tmp_path))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "real_readiness_passed" in blocker_names


def test_real_production_readiness_no_go_on_failed_pretrade_checklist(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    write_json(
        tmp_path / "pretrade_checklist.json",
        {
            "schema_version": 1,
            "decision": "PRETRADE_NO_GO",
            "passed": False,
            "broker_calls_executed": False,
        },
    )

    report = build_audit(args_for(tmp_path))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "real_pretrade_checklist_passed" in blocker_names
    assert "real_pretrade_checklist_decision" in blocker_names


def test_real_production_readiness_no_go_if_pretrade_checklist_touched_broker(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    write_json(
        tmp_path / "pretrade_checklist.json",
        {
            "schema_version": 1,
            "decision": "READY_FOR_BROKER_PREFLIGHT",
            "passed": True,
            "broker_calls_executed": True,
        },
    )

    report = build_audit(args_for(tmp_path))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "real_pretrade_checklist_no_broker_calls" in blocker_names


def test_real_production_readiness_no_go_on_account_mismatch(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path, health_acc_id=67890)

    report = build_audit(args_for(tmp_path))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "real_account_consistency" in blocker_names


def test_real_production_readiness_no_go_when_post_run_health_is_not_flat_required(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    health = json.loads((tmp_path / "health.json").read_text(encoding="utf-8"))
    health["require_flat"] = False
    write_json(tmp_path / "health.json", health)

    report = build_audit(args_for(tmp_path))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "real_health_require_flat" in blocker_names


def test_real_production_readiness_no_go_when_daily_lock_exists(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    lock_dir = tmp_path / ".real_daily_run.lock"
    lock_dir.mkdir()
    write_json(lock_dir / "metadata.json", {"pid": 999999, "session_date": SESSION})

    report = build_audit(args_for(tmp_path))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "real_daily_lock_clear" in blocker_names


def test_real_production_readiness_no_go_when_kill_switch_is_active(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    write_json(tmp_path / "REAL_TRADING_DISABLED.json", {"reason": "manual pause"})

    report = build_audit(args_for(tmp_path))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "real_kill_switch_clear" in blocker_names
    assert any("check_tqqq_real_kill_switch.py clear" in action for action in report["next_actions"])


def test_real_production_readiness_allows_current_launcher_lock_when_pid_matches(tmp_path: Path) -> None:
    write_all_dynamic_evidence(tmp_path)
    lock_dir = tmp_path / ".real_daily_run.lock"
    lock_dir.mkdir()
    pid = os.getpid()
    write_json(lock_dir / "metadata.json", {"pid": pid, "session_date": SESSION})
    args = args_for(tmp_path)
    args.allow_active_lock_pid = pid

    report = build_audit(args)

    assert report["decision"] == "READY_FOR_REAL_DAILY"
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["real_daily_lock_clear"]["status"] == "pass"
    assert "allowed_active_lock_pid=true" in checks["real_daily_lock_clear"]["detail"]


def test_real_production_readiness_human_review_required_keys_match_evidence_bundle() -> None:
    assert missing_required_human_review_report_keys(set(REQUIRED_FILE_KEYS)) == []
    assert "readiness_report_md" in HUMAN_REVIEW_REQUIRED_EVIDENCE_KEYS
    assert "operator_status_report" in HUMAN_REVIEW_REQUIRED_EVIDENCE_KEYS

    missing = missing_required_human_review_report_keys({"readiness_report_md"})

    assert "launch_preview_report" in missing
    assert "exit_summary_report" in missing
