from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from scripts.audit_tqqq_real_daily_ops import (
    POST_RUN_HEALTH_REQUIRED_CHECKS,
    POST_RUN_REQUIRED_FILES,
    PREFLIGHT_REQUIRED_CHECKS,
    build_audit,
)


SESSION = "2026-06-29"
SHA = "a" * 64


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def args_for(tmp_path: Path, *, phase: str = "pre_open") -> argparse.Namespace:
    daily_out_dir = tmp_path / "daily"
    broker_dir = daily_out_dir / "broker_real"
    return argparse.Namespace(
        session_date=SESSION,
        phase=phase,
        daily_out_dir=daily_out_dir,
        broker_dir=broker_dir,
        readiness_report=tmp_path / "readiness.json",
        preflight_report=broker_dir / f"real_preflight_check_{SESSION}.json",
        daily_index=daily_out_dir / f"daily_run_index_{SESSION}.json",
        health_report=tmp_path / "health" / f"futu_real_broker_health_check_{SESSION}.json",
        audit_out_dir=tmp_path / "audit",
        max_preflight_age_minutes=60,
    )


def write_readiness(tmp_path: Path, *, passed: bool = True) -> None:
    write_json(
        tmp_path / "readiness.json",
        {
            "session_date": SESSION,
            "mode": "real",
            "passed": passed,
            "checks": {} if passed else {"real_gate_acc_id": {"pass": False, "detail": "missing"}},
        },
    )


def write_preflight(tmp_path: Path, *, failed_check: str = "", generated_at_utc: str | None = None) -> None:
    broker_dir = tmp_path / "daily" / "broker_real"
    checks = {name: {"pass": True, "detail": "ok"} for name in PREFLIGHT_REQUIRED_CHECKS}
    if failed_check:
        checks[failed_check] = {"pass": False, "detail": "synthetic failure"}
    generated_at_utc = generated_at_utc or datetime.now(UTC).replace(microsecond=0).isoformat()
    write_json(
        broker_dir / f"real_preflight_check_{SESSION}.json",
        {
            "generated_at_utc": generated_at_utc,
            "session_date": SESSION,
            "passed": not bool(failed_check),
            "summary": {"account": {"acc_id": 12345, "security_firm": "FUTUSECURITIES"}},
            "checks": checks,
        },
    )


def write_daily_index(tmp_path: Path, *, status: str = "PASS") -> None:
    daily_out_dir = tmp_path / "daily"
    files = {
        name: {"exists": True, "size_bytes": 1, "sha256": SHA, "path": str(daily_out_dir / f"{name}.stub")}
        for name in POST_RUN_REQUIRED_FILES
    }
    write_json(
        daily_out_dir / f"daily_run_index_{SESSION}.json",
        {
            "session_date": SESSION,
            "mode": "real",
            "status": status,
            "daily_check_passed": status == "PASS",
            "failed_checks": [] if status == "PASS" else [{"check": "broker_sync_no_failures", "detail": "1"}],
            "failed_index_checks": [],
            "manifest_mode_matches": True,
            "manifest_date_matches": True,
            "counts": {"calc_log_rows": 2, "broker_sync_event_rows": 1},
            "broker_summary": {
                "trd_env": "REAL",
                "real_preflight": False,
                "real_mutation_enabled": True,
                "account": {"acc_id": 12345, "security_firm": "FUTUSECURITIES"},
            },
            "files": files,
        },
    )


def write_health(tmp_path: Path, *, passed: bool = True, acc_id: int = 12345, failed_check: str = "") -> None:
    checks = {name: {"pass": True, "detail": "ok"} for name in POST_RUN_HEALTH_REQUIRED_CHECKS}
    if failed_check:
        checks[failed_check] = {"pass": False, "detail": "synthetic failure"}
    write_json(
        tmp_path / "health" / f"futu_real_broker_health_check_{SESSION}.json",
        {
            "session_date": SESSION,
            "broker_prefix": "futu_real",
            "passed": passed and not bool(failed_check),
            "summary": {"account": {"acc_id": acc_id, "security_firm": "FUTUSECURITIES"}},
            "checks": checks,
        },
    )


def test_real_ops_audit_pre_open_go(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)

    report = build_audit(args_for(tmp_path, phase="pre_open"))

    assert report["decision"] == "GO"
    assert report["summary"]["failed_blockers"] == 0
    assert report["summary"]["missing_evidence"] == 0
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["preflight_fresh_for_pre_open"]["status"] == "pass"


def test_real_ops_audit_needs_evidence_without_preflight(tmp_path: Path) -> None:
    write_readiness(tmp_path)

    report = build_audit(args_for(tmp_path, phase="pre_open"))

    assert report["decision"] == "NEEDS_EVIDENCE"
    assert [item["name"] for item in report["missing_evidence"]] == ["preflight_report_exists"]
    assert all("${SESSION_DATE}" not in action for action in report["next_actions"])
    assert f"export FUTU_ACC_ID=... && bash scripts/run_tqqq_futu_real_preflight.sh {SESSION}" in report["next_actions"]


def test_real_ops_audit_no_go_on_existing_tqqq_position_gate(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path, failed_check="no_tqqq_position")

    report = build_audit(args_for(tmp_path, phase="pre_open"))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "preflight_passed" in blocker_names
    assert "preflight_check:no_tqqq_position" in blocker_names


def test_real_ops_audit_pre_open_no_go_on_stale_preflight(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    stale_time = (datetime.now(UTC) - timedelta(minutes=120)).replace(microsecond=0).isoformat()
    write_preflight(tmp_path, generated_at_utc=stale_time)

    report = build_audit(args_for(tmp_path, phase="pre_open"))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "preflight_fresh_for_pre_open" in blocker_names
    assert f"export FUTU_ACC_ID=... && bash scripts/run_tqqq_futu_real_preflight.sh {SESSION}" in report["next_actions"]


def test_real_ops_audit_post_run_go_when_logs_and_order_records_are_indexed(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_daily_index(tmp_path)
    write_health(tmp_path)

    report = build_audit(args_for(tmp_path, phase="post_run"))

    assert report["decision"] == "GO"
    required = {item["name"]: item for item in report["checks"] if item["required"]}
    assert required["daily_calc_logs_nonempty"]["status"] == "pass"
    assert required["daily_file:local_orders"]["status"] == "pass"
    assert required["daily_file:broker_orders"]["status"] == "pass"
    assert required["health_passed"]["status"] == "pass"
    assert required["health_account_matches_preflight"]["status"] == "pass"
    assert required["health_account_matches_daily_broker"]["status"] == "pass"
    assert "preflight_fresh_for_pre_open" not in required


def test_real_ops_audit_post_run_allows_older_morning_preflight(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    stale_time = (datetime.now(UTC) - timedelta(hours=7)).replace(microsecond=0).isoformat()
    write_preflight(tmp_path, generated_at_utc=stale_time)
    write_daily_index(tmp_path)
    write_health(tmp_path)

    report = build_audit(args_for(tmp_path, phase="post_run"))

    assert report["decision"] == "GO"


def test_real_ops_audit_post_run_no_go_on_failed_daily_index(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_daily_index(tmp_path, status="FAIL")
    write_health(tmp_path)

    report = build_audit(args_for(tmp_path, phase="post_run"))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "daily_index_status_pass" in blocker_names
    assert "daily_failed_checks_empty" in blocker_names


def test_real_ops_audit_post_run_no_go_on_failed_daily_index_evidence_check(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_daily_index(tmp_path)
    daily_index_path = tmp_path / "daily" / f"daily_run_index_{SESSION}.json"
    payload = json.loads(daily_index_path.read_text(encoding="utf-8"))
    payload["failed_index_checks"] = [
        {"check": "index_order_record_values_present:broker_submit_results", "detail": "missing exec_order_key"}
    ]
    write_json(daily_index_path, payload)
    write_health(tmp_path)

    report = build_audit(args_for(tmp_path, phase="post_run"))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "daily_index_failed_index_checks_empty" in blocker_names


def test_real_ops_audit_post_run_requires_health_report(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_daily_index(tmp_path)

    report = build_audit(args_for(tmp_path, phase="post_run"))

    assert report["decision"] == "NEEDS_EVIDENCE"
    assert [item["name"] for item in report["missing_evidence"]] == ["health_report_exists"]
    assert all("${SESSION_DATE}" not in action for action in report["next_actions"])
    assert any(f"run_tqqq_futu_real_health_snapshot.sh {SESSION}" in action for action in report["next_actions"])


def test_real_ops_audit_post_run_requires_health_account_match(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_daily_index(tmp_path)
    write_health(tmp_path, acc_id=67890)

    report = build_audit(args_for(tmp_path, phase="post_run"))

    assert report["decision"] == "NO_GO"
    blocker_names = {item["name"] for item in report["blockers"]}
    assert "health_account_matches_preflight" in blocker_names
    assert "health_account_matches_daily_broker" in blocker_names
