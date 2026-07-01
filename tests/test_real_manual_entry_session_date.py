from __future__ import annotations

import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def isolated_real_roots(tmp_path: Path) -> dict[str, str]:
    return {
        "NUGGET_TQQQ_REAL_OUT_ROOT": str(tmp_path / "real_daily"),
        "NUGGET_TQQQ_REAL_PREFLIGHT_OUT_ROOT": str(tmp_path / "preflight"),
        "NUGGET_TQQQ_REAL_HEALTH_OUT_ROOT": str(tmp_path / "health"),
        "NUGGET_TQQQ_REAL_LAUNCH_REFUSAL_ROOT": str(tmp_path / "launch_refusal"),
        "NUGGET_TQQQ_REAL_RERUN_ARCHIVE_ROOT": str(tmp_path / "archives"),
        "NUGGET_TQQQ_READINESS_ROOT": str(tmp_path / "readiness"),
        "NUGGET_TQQQ_REAL_LAUNCH_PREVIEW_ROOT": str(tmp_path / "launch_preview"),
        "NUGGET_TQQQ_REAL_PRETRADE_ROOT": str(tmp_path / "pretrade"),
        "NUGGET_TQQQ_REAL_OPS_AUDIT_ROOT": str(tmp_path / "ops_audit"),
        "NUGGET_TQQQ_REAL_PRODUCTION_ROOT": str(tmp_path / "production"),
        "NUGGET_TQQQ_REAL_STATUS_ROOT": str(tmp_path / "status"),
        "NUGGET_TQQQ_REAL_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        "NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT": str(tmp_path / "launchd"),
    }


def run_script(script: str, env_updates: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(env_updates)
    return subprocess.run(
        ["bash", str(ROOT / script), "1900-01-01"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def assert_refused_before_executor(proc: subprocess.CompletedProcess[str], label: str) -> None:
    assert proc.returncode == 2
    assert f"Refusing REAL {label}: session date 1900-01-01 is not America/New_York today" in proc.stderr
    assert "NUGGET_TQQQ_REAL_ALLOW_NON_TODAY_SESSION=1" in proc.stderr
    assert "run_tqqq_futu_sim_executor.py" not in proc.stdout


def test_real_preflight_refuses_non_today_session_before_broker_call(tmp_path: Path) -> None:
    env = isolated_real_roots(tmp_path)
    env["FUTU_ACC_ID"] = "12345"
    proc = run_script(
        "scripts/run_tqqq_futu_real_preflight.sh",
        env,
    )

    assert_refused_before_executor(proc, "preflight")
    refusal = tmp_path / "preflight" / "1900-01-01" / "real_preflight_check_1900-01-01.json"
    assert refusal.exists()
    status = tmp_path / "status" / "1900-01-01" / "real_daily_status_1900-01-01.json"
    evidence = tmp_path / "evidence" / "1900-01-01" / "real_evidence_bundle_1900-01-01.json"
    assert status.exists()
    assert evidence.exists()
    assert "session_date_not_today_et" in status.read_text(encoding="utf-8")
    assert "session_date_not_today_et" in evidence.read_text(encoding="utf-8")


def test_real_health_snapshot_refuses_non_today_session_before_broker_call(tmp_path: Path) -> None:
    env = isolated_real_roots(tmp_path)
    env.update({"FUTU_ACC_ID": "12345", "NUGGET_TQQQ_REAL_HEALTH_SNAPSHOT": "1"})
    proc = run_script(
        "scripts/run_tqqq_futu_real_health_snapshot.sh",
        env,
    )

    assert_refused_before_executor(proc, "health snapshot")
    refusal = tmp_path / "health" / "1900-01-01" / "futu_real_broker_health_check_1900-01-01.json"
    assert refusal.exists()
    status = tmp_path / "status" / "1900-01-01" / "real_daily_status_1900-01-01.json"
    evidence = tmp_path / "evidence" / "1900-01-01" / "real_evidence_bundle_1900-01-01.json"
    assert status.exists()
    assert evidence.exists()
    assert "session_date_not_today_et" in status.read_text(encoding="utf-8")
    assert "session_date_not_today_et" in evidence.read_text(encoding="utf-8")


def test_real_health_snapshot_refuses_without_snapshot_gate_before_broker_call(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.pop("NUGGET_TQQQ_REAL_HEALTH_SNAPSHOT", None)
    env["FUTU_ACC_ID"] = "12345"
    env.update(isolated_real_roots(tmp_path))

    proc = subprocess.run(
        ["bash", str(ROOT / "scripts/run_tqqq_futu_real_health_snapshot.sh"), "2026-06-29"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 2
    assert "Refusing REAL health snapshot: set NUGGET_TQQQ_REAL_HEALTH_SNAPSHOT=1" in proc.stderr
    assert "run_tqqq_futu_sim_executor.py" not in proc.stdout
    refusal = tmp_path / "health" / "2026-06-29" / "futu_real_broker_health_check_2026-06-29.json"
    assert refusal.exists()
    status = tmp_path / "status" / "2026-06-29" / "real_daily_status_2026-06-29.json"
    evidence = tmp_path / "evidence" / "2026-06-29" / "real_evidence_bundle_2026-06-29.json"
    post_run_audit = tmp_path / "ops_audit" / "2026-06-29" / "real_ops_audit_post_run_2026-06-29.json"
    assert status.exists()
    assert evidence.exists()
    assert post_run_audit.exists()
    assert "missing_health_snapshot_gate" in status.read_text(encoding="utf-8")
    assert "missing_health_snapshot_gate" in evidence.read_text(encoding="utf-8")


def test_real_health_snapshot_refreshes_operator_evidence_after_successful_checker() -> None:
    script = (ROOT / "scripts/run_tqqq_futu_real_health_snapshot.sh").read_text(encoding="utf-8")

    checker_pos = script.index("running REAL broker health checker")
    success_refresh_pos = script.index("refresh_health_success_evidence", checker_pos)
    finished_pos = script.index("finished_at_utc")

    assert checker_pos < success_refresh_pos < finished_pos
    assert "refresh_health_operator_evidence()" in script
    assert 'refresh_health_operator_evidence "health refusal"' in script
    assert 'refresh_health_operator_evidence "health success"' in script
    assert "--health-report \"$health_report\"" in script
    assert "--post-run-audit \"$post_run_audit\"" in script


def test_real_emergency_stop_refreshes_operator_evidence_after_successful_checker() -> None:
    script = (ROOT / "scripts/run_tqqq_futu_real_emergency_stop.sh").read_text(encoding="utf-8")

    checker_pos = script.index("running REAL emergency stop output checker")
    success_refresh_pos = script.index("refresh_emergency_operator_evidence", checker_pos)
    finished_pos = script.index("finished_at_utc")

    assert checker_pos < success_refresh_pos < finished_pos
    assert "refresh_emergency_operator_evidence()" in script
    assert "refreshing REAL operator status/evidence after emergency stop" in script
    assert "--emergency-root \"$OUT_ROOT\"" in script
    assert "--emergency-out-dir \"$OUT_DIR\"" in script
    assert "--emergency-check \"$OUT_DIR/real_emergency_stop_check_${SESSION_DATE}.json\"" in script


def test_real_emergency_stop_refuses_non_today_session_before_broker_call() -> None:
    proc = run_script(
        "scripts/run_tqqq_futu_real_emergency_stop.sh",
        {
            "FUTU_ACC_ID": "12345",
            "NUGGET_TQQQ_REAL_EMERGENCY_STOP": "1",
            "NUGGET_ALLOW_REAL_TRADING": "1",
            "NUGGET_REAL_TRADING_CONFIRMATION": "I_ACCEPT_REAL_TQQQ_TRADING",
        },
    )

    assert_refused_before_executor(proc, "emergency stop")
