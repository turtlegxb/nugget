from __future__ import annotations

import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_tqqq_futu_real_preflight.sh"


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


def test_real_preflight_launcher_requires_explicit_futu_account() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    gate_pos = text.index("Refusing REAL preflight: set FUTU_ACC_ID")
    executor_pos = text.index("scripts/run_tqqq_futu_sim_executor.py")

    assert gate_pos < executor_pos
    assert 'if [[ -z "${FUTU_ACC_ID:-}" || "${FUTU_ACC_ID:-0}" == "0" ]]; then' in text
    assert 'echo "futu_acc_id=${FUTU_ACC_ID}"' in text
    assert '--acc-id "$FUTU_ACC_ID"' in text
    assert '--expected-acc-id "$FUTU_ACC_ID"' in text


def test_real_preflight_launcher_refreshes_operator_evidence_after_successful_checker() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    checker_pos = text.index("running REAL preflight output checker")
    success_refresh_pos = text.index("refresh_preflight_success_evidence", checker_pos)
    finished_pos = text.index("finished_at_utc")

    assert checker_pos < success_refresh_pos < finished_pos
    assert "refresh_preflight_operator_evidence()" in text
    assert 'refresh_preflight_operator_evidence "preflight refusal"' in text
    assert 'refresh_preflight_operator_evidence "preflight success"' in text
    assert "--preflight-report \"$preflight_report\"" in text
    assert "--pre-open-audit \"$pre_open_audit\"" in text


def test_real_preflight_launcher_refuses_without_account_before_opend_call(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.pop("FUTU_ACC_ID", None)
    env.update(isolated_real_roots(tmp_path))

    proc = subprocess.run(
        ["bash", str(SCRIPT), "2026-06-29"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 2
    assert "Refusing REAL preflight: set FUTU_ACC_ID" in proc.stderr
    assert "run_tqqq_futu_sim_executor.py" not in proc.stdout
    refusal = tmp_path / "preflight" / "2026-06-29" / "real_preflight_check_2026-06-29.json"
    assert refusal.exists()
    assert '"broker_calls_executed": false' in refusal.read_text(encoding="utf-8")
    status = tmp_path / "status" / "2026-06-29" / "real_daily_status_2026-06-29.json"
    evidence = tmp_path / "evidence" / "2026-06-29" / "real_evidence_bundle_2026-06-29.json"
    pre_open_audit = tmp_path / "ops_audit" / "2026-06-29" / "real_ops_audit_pre_open_2026-06-29.json"
    assert status.exists()
    assert evidence.exists()
    assert pre_open_audit.exists()
    assert "missing_futu_acc_id" in status.read_text(encoding="utf-8")
    assert "missing_futu_acc_id" in evidence.read_text(encoding="utf-8")
