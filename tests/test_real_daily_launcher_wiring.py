from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_tqqq_daily_futu_real_trade.sh"


def test_real_daily_launcher_runs_readiness_before_preflight() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    lock_pos = text.index('if mkdir "$LOCK_DIR"')
    preview_pos = text.index("writing REAL launch preview")
    readiness_pos = text.index("running REAL readiness checker")
    preflight_pos = text.index("running REAL read-only preflight")

    assert lock_pos < preview_pos < readiness_pos < preflight_pos
    assert "scripts/preview_tqqq_real_daily_launch.py" in text
    assert '--allow-active-lock-pid "$$"' in text
    assert "scripts/check_tqqq_live_readiness.py" in text
    assert "--mode real" in text
    assert '--env-file "$LAUNCHD_ENV_FILE"' in text


def test_real_daily_launcher_has_single_instance_lock() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    completed_guard_pos = text.index("check_tqqq_real_completed_run_guard.py")
    lock_pos = text.index('if mkdir "$LOCK_DIR"')

    assert completed_guard_pos < lock_pos
    assert 'LOCK_DIR="${OUT_DIR}/.real_daily_run.lock"' in text
    assert 'Refusing REAL daily run: lock exists at ${LOCK_DIR}.' in text
    assert '"pid":%s' in text
    assert 'rm -rf "$LOCK_DIR"' in text
    assert "trap cleanup EXIT" in text


def test_real_daily_launcher_refuses_non_today_session_before_outputs_and_broker_call(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.update(
        {
            "FUTU_ACC_ID": "12345",
            "NUGGET_TQQQ_REAL_DAILY_ENABLED": "1",
            "NUGGET_ALLOW_REAL_TRADING": "1",
            "NUGGET_REAL_TRADING_CONFIRMATION": "I_ACCEPT_REAL_TQQQ_TRADING",
            "NUGGET_TQQQ_REAL_OUT_ROOT": str(tmp_path / "real_daily"),
            "NUGGET_TQQQ_REAL_PREFLIGHT_OUT_ROOT": str(tmp_path / "preflight"),
            "NUGGET_TQQQ_REAL_HEALTH_OUT_ROOT": str(tmp_path / "health"),
            "NUGGET_TQQQ_REAL_LAUNCH_REFUSAL_ROOT": str(tmp_path / "launch_refusal"),
            "NUGGET_TQQQ_REAL_RERUN_ARCHIVE_ROOT": str(tmp_path / "archives"),
            "NUGGET_TQQQ_REAL_KILL_SWITCH_PATH": str(tmp_path / "REAL_TRADING_DISABLED.json"),
            "NUGGET_TQQQ_READINESS_ROOT": str(tmp_path / "readiness"),
            "NUGGET_TQQQ_REAL_LAUNCH_PREVIEW_ROOT": str(tmp_path / "launch_preview"),
            "NUGGET_TQQQ_REAL_PRETRADE_ROOT": str(tmp_path / "pretrade"),
            "NUGGET_TQQQ_REAL_OPS_AUDIT_ROOT": str(tmp_path / "ops_audit"),
            "NUGGET_TQQQ_REAL_PRODUCTION_ROOT": str(tmp_path / "production"),
            "NUGGET_TQQQ_REAL_STATUS_ROOT": str(tmp_path / "status"),
            "NUGGET_TQQQ_REAL_EVIDENCE_ROOT": str(tmp_path / "evidence"),
            "NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT": str(tmp_path / "launchd"),
        }
    )

    proc = subprocess.run(
        ["bash", str(SCRIPT), "1900-01-01"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 2
    assert "Refusing REAL daily run: session date 1900-01-01 is not America/New_York today" in proc.stderr
    assert "Use the current New York session date for REAL daily trading." in proc.stderr
    assert "run_tqqq_futu_sim_executor.py" not in proc.stdout
    assert not (tmp_path / "real_daily" / "1900-01-01").exists()
    refusal = tmp_path / "launch_refusal" / "1900-01-01" / "real_daily_launch_refusal_1900-01-01.json"
    assert refusal.exists()
    assert '"reason_code": "session_date_not_today_et"' in refusal.read_text(encoding="utf-8")
    status = tmp_path / "status" / "1900-01-01" / "real_daily_status_1900-01-01.json"
    evidence = tmp_path / "evidence" / "1900-01-01" / "real_evidence_bundle_1900-01-01.json"
    assert status.exists()
    assert evidence.exists()
    assert "session_date_not_today_et" in status.read_text(encoding="utf-8")
    assert "session_date_not_today_et" in evidence.read_text(encoding="utf-8")


def test_real_daily_launcher_refuses_closed_market_before_outputs_and_broker_call(tmp_path: Path) -> None:
    session_date = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    override = tmp_path / "calendar_overrides.json"
    override.write_text('{"closed":{"' + session_date + '":"unit_test_closure"}}\n', encoding="utf-8")
    env = os.environ.copy()
    env.update(
        {
            "FUTU_ACC_ID": "12345",
            "NUGGET_TQQQ_REAL_DAILY_ENABLED": "1",
            "NUGGET_ALLOW_REAL_TRADING": "1",
            "NUGGET_REAL_TRADING_CONFIRMATION": "I_ACCEPT_REAL_TQQQ_TRADING",
            "NUGGET_TQQQ_REAL_OUT_ROOT": str(tmp_path / "real_daily"),
            "NUGGET_TQQQ_REAL_PREFLIGHT_OUT_ROOT": str(tmp_path / "preflight"),
            "NUGGET_TQQQ_REAL_HEALTH_OUT_ROOT": str(tmp_path / "health"),
            "NUGGET_TQQQ_REAL_LAUNCH_REFUSAL_ROOT": str(tmp_path / "launch_refusal"),
            "NUGGET_TQQQ_REAL_RERUN_ARCHIVE_ROOT": str(tmp_path / "archives"),
            "NUGGET_TQQQ_REAL_KILL_SWITCH_PATH": str(tmp_path / "REAL_TRADING_DISABLED.json"),
            "NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE": str(override),
            "NUGGET_TQQQ_READINESS_ROOT": str(tmp_path / "readiness"),
            "NUGGET_TQQQ_REAL_LAUNCH_PREVIEW_ROOT": str(tmp_path / "launch_preview"),
            "NUGGET_TQQQ_REAL_PRETRADE_ROOT": str(tmp_path / "pretrade"),
            "NUGGET_TQQQ_REAL_OPS_AUDIT_ROOT": str(tmp_path / "ops_audit"),
            "NUGGET_TQQQ_REAL_PRODUCTION_ROOT": str(tmp_path / "production"),
            "NUGGET_TQQQ_REAL_STATUS_ROOT": str(tmp_path / "status"),
            "NUGGET_TQQQ_REAL_EVIDENCE_ROOT": str(tmp_path / "evidence"),
            "NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT": str(tmp_path / "launchd"),
        }
    )

    proc = subprocess.run(
        ["bash", str(SCRIPT), session_date],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 2
    assert f"Refusing REAL daily run: US market is closed for NY session {session_date}." in proc.stderr
    assert "unit_test_closure" in proc.stderr
    assert "run_tqqq_futu_sim_executor.py" not in proc.stdout
    assert not (tmp_path / "real_daily" / session_date).exists()
    refusal = tmp_path / "launch_refusal" / session_date / f"real_daily_launch_refusal_{session_date}.json"
    assert refusal.exists()
    assert '"reason_code": "us_market_closed"' in refusal.read_text(encoding="utf-8")
    status = tmp_path / "status" / session_date / f"real_daily_status_{session_date}.json"
    evidence = tmp_path / "evidence" / session_date / f"real_evidence_bundle_{session_date}.json"
    assert status.exists()
    assert evidence.exists()
    assert "us_market_closed" in status.read_text(encoding="utf-8")
    assert "us_market_closed" in evidence.read_text(encoding="utf-8")


def test_real_daily_launcher_refuses_completed_same_day_run_without_rerun_override() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'RERUN_ALLOWED="${NUGGET_TQQQ_REAL_RERUN_ALLOWED:-0}"' in text
    completed_guard_call = text[text.index("COMPLETED_GUARD_ARGS=(") : text.index("if [[ \"$RERUN_ALLOWED\" == \"1\" ]]")]
    assert '--session-date "$SESSION_DATE"' in completed_guard_call
    assert '--daily-out-dir "$OUT_DIR"' in completed_guard_call
    assert '--ops-audit-root "$OPS_AUDIT_ROOT"' in completed_guard_call
    assert '--evidence-root "$EVIDENCE_ROOT"' in completed_guard_call
    assert "scripts/check_tqqq_real_completed_run_guard.py" in text
    assert "completed REAL daily evidence already exists" in text
    assert 'refuse_launch "completed_run_exists" "$REFUSAL_MESSAGE"' in text
    assert "NUGGET_TQQQ_REAL_RERUN_ALLOWED=1" in text


def test_real_daily_launcher_refuses_partial_outputs_without_partial_rerun_override() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'PARTIAL_RERUN_ALLOWED="${NUGGET_TQQQ_REAL_PARTIAL_RERUN_ALLOWED:-0}"' in text
    assert "PARTIAL_GUARD_ARGS=(" in text
    assert "--session-date \"$SESSION_DATE\"" in text
    assert "--daily-out-dir \"$OUT_DIR\"" in text
    assert '--launch-preview-root "$LAUNCH_PREVIEW_ROOT"' in text
    assert '--readiness-root "$READINESS_ROOT"' in text
    assert '--pretrade-root "$PRETRADE_ROOT"' in text
    assert '--launch-refusal-root "$LAUNCH_REFUSAL_ROOT"' in text
    assert "--preflight-root \"$PREFLIGHT_OUT_ROOT\"" in text
    assert "--health-root \"$HEALTH_OUT_ROOT\"" in text
    assert '--ops-audit-root "$OPS_AUDIT_ROOT"' in text
    assert '--production-root "$PRODUCTION_ROOT"' in text
    assert '--status-root "$STATUS_ROOT"' in text
    assert '--evidence-root "$EVIDENCE_ROOT"' in text
    assert "scripts/check_tqqq_real_partial_outputs_guard.py" in text
    assert "partial REAL daily outputs already exist" in text
    assert 'refuse_launch "partial_outputs_exist" "$REFUSAL_MESSAGE"' in text
    assert "NUGGET_TQQQ_REAL_PARTIAL_RERUN_ALLOWED=1" in text


def test_real_daily_launcher_propagates_launchd_env_and_agent_paths_to_audits() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'LAUNCHD_RENDERED_AGENT_DIR="${NUGGET_TQQQ_REAL_LAUNCHD_RENDERED_AGENT_DIR:-data/live/tqqq_launchd}"' in text
    assert 'LAUNCHD_INSTALLED_AGENT_DIR="${NUGGET_TQQQ_REAL_LAUNCHD_AGENT_DIR:-${HOME}/Library/LaunchAgents}"' in text
    assert 'LAUNCHD_ENV_FILE="${NUGGET_TQQQ_REAL_ENV_FILE:-${ROOT_DIR}/config/tqqq_real_launchd.env}"' in text

    production_function = text[text.index("run_production_readiness_audit()") : text.index("run_operator_status()")]
    assert '--launchd-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR"' in production_function
    assert '--launchd-env-file "$LAUNCHD_ENV_FILE"' in production_function

    status_function = text[text.index("run_operator_status()") : text.index("write_evidence_bundle()")]
    assert '--launchd-agent-dir "$LAUNCHD_RENDERED_AGENT_DIR"' in status_function
    assert '--installed-launchd-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR"' in status_function
    assert '--launchd-env-file "$LAUNCHD_ENV_FILE"' in status_function

    refusal_function = text[text.index("refresh_launch_refusal_evidence()") : text.index("refuse_launch()")]
    assert '--launchd-agent-dir "$LAUNCHD_RENDERED_AGENT_DIR"' in refusal_function
    assert '--installed-launchd-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR"' in refusal_function
    assert '--launchd-env-file "$LAUNCHD_ENV_FILE"' in refusal_function


def test_real_daily_launcher_refreshes_status_and_evidence_for_all_pre_live_refusals() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert "refuse_launch()" in text
    assert "write_launch_refusal \"$reason_code\" \"$message\"" in text
    assert "refresh_launch_refusal_evidence" in text
    for reason_code in [
        "kill_switch_active",
        "missing_real_daily_enabled_gate",
        "missing_allow_real_trading_gate",
        "missing_real_trading_confirmation",
        "missing_futu_acc_id",
        "session_date_not_today_et",
        "us_market_closed",
        "us_market_session_checker_failed",
        "invalid_max_broker_sync_failures",
        "completed_run_exists",
        "partial_outputs_exist",
    ]:
        assert f'refuse_launch "{reason_code}" "$REFUSAL_MESSAGE"' in text
    lock_refusal_pos = text.index('write_launch_refusal "lock_exists" "$REFUSAL_MESSAGE"')
    assert "refresh_launch_refusal_evidence" in text[lock_refusal_pos:]


def test_real_daily_launcher_archives_existing_outputs_before_supervised_rerun() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    partial_guard_pos = text.index("check_tqqq_real_partial_outputs_guard.py")
    archive_pos = text.index("archiving existing REAL daily outputs before supervised rerun")
    run_log_pos = text.index('RUN_LOG="${LOG_DIR}/real_runner_${SESSION_DATE}_')

    assert partial_guard_pos < archive_pos < run_log_pos
    assert 'RERUN_ARCHIVE_ROOT="${NUGGET_TQQQ_REAL_RERUN_ARCHIVE_ROOT:-data/live/tqqq_real_rerun_archives}"' in text
    assert "scripts/archive_tqqq_real_rerun_outputs.py" in text
    assert "--archive-root \"$RERUN_ARCHIVE_ROOT\"" in text
    assert "--rerun-archive-root \"$RERUN_ARCHIVE_ROOT\"" in text
    assert "--reason \"launcher_supervised_rerun\"" in text


def test_real_daily_launcher_runs_post_run_audit_after_index() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    index_pos = text.index("writing daily run index")
    health_pos = text.index("running post-run REAL broker health snapshot")
    audit_pos = text.index("running post-run REAL ops audit")

    assert index_pos < health_pos < audit_pos
    assert "scripts/audit_tqqq_real_daily_ops.py" in text
    assert "--phase post_run" in text
    assert "--health-report" in text
    assert "--require-flat || HEALTH_CHECK_STATUS=$?" in text
    assert '--expected-acc-id "$FUTU_ACC_ID"' in text
    assert "ops_audit_exit_status=${OPS_AUDIT_STATUS}" in text
    assert "real_ops_audit_post_run_${SESSION_DATE}.json" in text


def test_real_daily_launcher_writes_final_audits_and_evidence_bundle() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    ops_pos = text.index("running post-run REAL ops audit")
    production_pos = text.index("running REAL production readiness audit")
    status_pos = text.index("running REAL daily operator status")
    bundle_pos = text.index("writing REAL daily evidence bundle")
    exit_summary_pos = text.index("writing REAL daily exit summary")
    final_index_pos = text.index("refreshing daily run index after exit summary")
    final_bundle_pos = text.index("refreshing REAL daily evidence bundle after exit summary")
    final_exit_summary_pos = text.index("refreshing REAL daily exit summary after finalizers")
    terminal_index_pos = text.index("refreshing daily run index after final exit summary")
    terminal_bundle_pos = text.index("refreshing REAL daily evidence bundle after final exit summary")

    assert (
        ops_pos
        < production_pos
        < status_pos
        < bundle_pos
        < exit_summary_pos
        < final_index_pos
        < final_bundle_pos
        < final_exit_summary_pos
        < terminal_index_pos
        < terminal_bundle_pos
    )
    assert "scripts/audit_tqqq_real_production_readiness.py" in text
    assert "scripts/summarize_tqqq_real_daily_status.py" in text
    assert "scripts/archive_tqqq_real_daily_evidence_bundle.py" in text
    assert "scripts/write_tqqq_real_daily_exit_summary.py" in text
    assert '--allow-active-lock-pid "$$"' in text
    assert "production_audit_exit_status=${PRODUCTION_AUDIT_STATUS}" in text
    assert "operator_status_exit_status=${OPERATOR_STATUS}" in text
    assert "evidence_bundle_exit_status=${EVIDENCE_BUNDLE_STATUS}" in text
    assert "exit_summary_exit_status=${EXIT_SUMMARY_STATUS}" in text
    assert "final_index_exit_status=${FINAL_INDEX_STATUS}" in text
    assert "final_evidence_bundle_exit_status=${FINAL_EVIDENCE_BUNDLE_STATUS}" in text
    assert "final_exit_summary_exit_status=${FINAL_EXIT_SUMMARY_STATUS}" in text
    assert "terminal_index_exit_status=${TERMINAL_INDEX_STATUS}" in text
    assert "terminal_evidence_bundle_exit_status=${TERMINAL_EVIDENCE_BUNDLE_STATUS}" in text
    assert "real_evidence_bundle_${SESSION_DATE}.json" in text
    assert "real_daily_exit_summary_${SESSION_DATE}.json" in text


def test_real_daily_launcher_records_runtime_paths_in_daily_manifest() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    manifest_call = text[text.index("writing daily run manifest") : text.index("starting Futu sub live-paper runner")]

    for token in [
        '--readiness-root "$READINESS_ROOT"',
        '--pretrade-root "$PRETRADE_ROOT"',
        '--launch-preview-root "$LAUNCH_PREVIEW_ROOT"',
        '--launch-refusal-root "$LAUNCH_REFUSAL_ROOT"',
        '--preflight-root "$PREFLIGHT_OUT_ROOT"',
        '--health-root "$HEALTH_OUT_ROOT"',
        '--ops-audit-root "$OPS_AUDIT_ROOT"',
        '--production-root "$PRODUCTION_ROOT"',
        '--status-root "$STATUS_ROOT"',
        '--evidence-root "$EVIDENCE_ROOT"',
        '--rerun-archive-root "$RERUN_ARCHIVE_ROOT"',
        '--launchd-out-root "$LAUNCHD_OUT_ROOT"',
        '--launchd-rendered-agent-dir "$LAUNCHD_RENDERED_AGENT_DIR"',
        '--launchd-installed-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR"',
        '--launchd-env-file "$LAUNCHD_ENV_FILE"',
        '--kill-switch-path "$KILL_SWITCH_PATH"',
        '--max-broker-sync-failures "$MAX_BROKER_SYNC_FAILURES"',
    ]:
        assert token in manifest_call


def test_real_daily_launcher_finalizes_early_failures_before_live_runner() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    finalizer_pos = text.index("finalize_early_failure()")
    preview_pos = text.index("writing REAL launch preview")
    readiness_pos = text.index("running REAL readiness checker")
    preflight_pos = text.index("running REAL read-only preflight")
    preflight_check_pos = text.index("checking REAL read-only preflight outputs")
    pre_open_audit_pos = text.index("running pre-open REAL ops audit")
    artifact_pos = text.index("building deployment artifact")
    manifest_pos = text.index("writing daily run manifest")
    live_pos = text.index("starting Futu sub live-paper runner in background")

    assert (
        finalizer_pos
        < preview_pos
        < readiness_pos
        < preflight_pos
        < preflight_check_pos
        < pre_open_audit_pos
        < artifact_pos
        < manifest_pos
        < live_pos
    )
    assert "LAUNCH_PREVIEW_STATUS=0" in text
    assert "READINESS_STATUS=0" in text
    assert "PREFLIGHT_STATUS=0" in text
    assert "PREFLIGHT_CHECK_STATUS=0" in text
    assert "PRE_OPEN_OPS_AUDIT_STATUS=0" in text
    assert "DEPLOYMENT_ARTIFACT_STATUS=0" in text
    assert "MODEL_BUNDLE_STATUS=0" in text
    assert "MANIFEST_STATUS=0" in text
    assert "early_failure_stage=${stage}" in text
    assert "writing early daily run index after ${stage} failure" in text
    assert "running early REAL production readiness audit after ${stage} failure" in text
    assert "running early REAL daily operator status after ${stage} failure" in text
    assert "writing early REAL daily evidence bundle after ${stage} failure" in text
    assert "writing early REAL daily exit summary after ${stage} failure" in text
    assert "refreshing early daily run index after exit summary" in text
    assert "refreshing early REAL daily evidence bundle after exit summary" in text
    assert "refreshing early REAL daily exit summary after finalizers" in text
    assert "refreshing early daily run index after final exit summary" in text
    assert "refreshing early REAL daily evidence bundle after final exit summary" in text
    assert '--launch-preview-status "$LAUNCH_PREVIEW_STATUS"' in text
    assert '--readiness-status "$READINESS_STATUS"' in text
    assert '--preflight-status "$PREFLIGHT_STATUS"' in text
    assert '--preflight-check-status "$PREFLIGHT_CHECK_STATUS"' in text
    assert '--pre-open-ops-audit-status "$PRE_OPEN_OPS_AUDIT_STATUS"' in text
    assert '--deployment-artifact-status "$DEPLOYMENT_ARTIFACT_STATUS"' in text
    assert '--model-bundle-status "$MODEL_BUNDLE_STATUS"' in text
    assert '--manifest-status "$MANIFEST_STATUS"' in text
    assert '--exit-summary "$OUT_DIR/real_daily_exit_summary_${SESSION_DATE}.json"' in text
    assert "early_terminal_index_exit_status=${EARLY_TERMINAL_INDEX_STATUS}" in text
    assert "early_terminal_evidence_bundle_exit_status=${EARLY_TERMINAL_EVIDENCE_STATUS}" in text
    assert 'finalize_early_failure "launch_preview" "$LAUNCH_PREVIEW_STATUS"' in text
    assert 'finalize_early_failure "readiness" "$READINESS_STATUS"' in text
    assert 'finalize_early_failure "preflight" "$PREFLIGHT_STATUS"' in text
    assert 'finalize_early_failure "preflight_checker" "$PREFLIGHT_CHECK_STATUS"' in text
    assert 'finalize_early_failure "pre_open_ops_audit" "$PRE_OPEN_OPS_AUDIT_STATUS"' in text
    assert 'finalize_early_failure "deployment_artifact" "$DEPLOYMENT_ARTIFACT_STATUS"' in text
    assert 'finalize_early_failure "model_bundle" "$MODEL_BUNDLE_STATUS"' in text
    assert 'finalize_early_failure "manifest" "$MANIFEST_STATUS"' in text


def test_real_daily_launcher_archives_preflight_and_runs_pre_open_audit_before_live() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    preflight_pos = text.index("running REAL read-only preflight")
    preflight_check_pos = text.index("checking REAL read-only preflight outputs")
    archive_pos = text.index("archive_preflight_outputs_if_present", preflight_check_pos)
    pre_open_audit_pos = text.index("running pre-open REAL ops audit")
    live_pos = text.index("starting Futu sub live-paper runner in background")

    assert preflight_pos < preflight_check_pos < archive_pos < pre_open_audit_pos < live_pos
    assert 'PREFLIGHT_OUT_ROOT="${NUGGET_TQQQ_REAL_PREFLIGHT_OUT_ROOT:-data/live/tqqq_real_preflight}"' in text
    assert 'cp "${BROKER_OUT_DIR}/${preflight_file}" "${PREFLIGHT_OUT_DIR}/${preflight_file}"' in text
    assert '--expected-acc-id "$FUTU_ACC_ID"' in text
    assert "--phase pre_open" in text
    assert "--preflight-report \"$PREFLIGHT_OUT_DIR/real_preflight_check_${SESSION_DATE}.json\"" in text
    assert "pre_open_ops_audit=${OPS_AUDIT_ROOT}/${SESSION_DATE}/real_ops_audit_pre_open_${SESSION_DATE}.json" in text


def test_real_daily_launcher_preserves_root_cause_exit_priority() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    broker_sync_exit_pos = text.index('if [[ "$BROKER_SYNC_STATUS" -ne 0 ]]')
    live_exit_pos = text.index('if [[ "$LIVE_STATUS" -ne 0 ]]')
    recon_exit_pos = text.index('if [[ "$RECON_STATUS" -ne 0 ]]')
    blotter_exit_pos = text.index('if [[ "$BLOTTER_STATUS" -ne 0 ]]')
    check_exit_pos = text.index('if [[ "$CHECK_STATUS" -ne 0 ]]')
    health_exit_pos = text.index('if [[ "$HEALTH_STATUS" -ne 0 ]]')
    audit_exit_pos = text.index('if [[ "$OPS_AUDIT_STATUS" -ne 0 ]]')
    production_exit_pos = text.index('if [[ "$PRODUCTION_AUDIT_STATUS" -ne 0 ]]')
    status_exit_pos = text.index('if [[ "$OPERATOR_STATUS" -ne 0 ]]')
    exit_summary_exit_pos = text.index('if [[ "$EXIT_SUMMARY_STATUS" -ne 0 ]]')
    final_index_exit_pos = text.index('if [[ "$FINAL_INDEX_STATUS" -ne 0 ]]')
    final_bundle_exit_pos = text.index('if [[ "$FINAL_EVIDENCE_BUNDLE_STATUS" -ne 0 ]]')
    final_exit_summary_exit_pos = text.index('if [[ "$FINAL_EXIT_SUMMARY_STATUS" -ne 0 ]]')
    terminal_index_exit_pos = text.index('if [[ "$TERMINAL_INDEX_STATUS" -ne 0 ]]')
    terminal_bundle_exit_pos = text.index('if [[ "$TERMINAL_EVIDENCE_BUNDLE_STATUS" -ne 0 ]]')

    assert (
        broker_sync_exit_pos
        < live_exit_pos
        < recon_exit_pos
        < blotter_exit_pos
        < check_exit_pos
        < health_exit_pos
        < audit_exit_pos
        < production_exit_pos
        < status_exit_pos
        < exit_summary_exit_pos
        < final_index_exit_pos
        < final_bundle_exit_pos
        < final_exit_summary_exit_pos
        < terminal_index_exit_pos
        < terminal_bundle_exit_pos
    )
    assert 'if [[ "$EVIDENCE_BUNDLE_STATUS" -ne 0 ]]' not in text


def test_real_daily_launcher_aborts_after_consecutive_broker_sync_failures() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'MAX_BROKER_SYNC_FAILURES="${MAX_BROKER_SYNC_FAILURES:-3}"' in text
    assert "MAX_BROKER_SYNC_FAILURES must be a non-negative integer" in text
    assert "BROKER_SYNC_FAILURES=0" in text
    assert "BROKER_SYNC_STATUS=0" in text
    assert 'if [[ "$MAX_BROKER_SYNC_FAILURES" -gt 0 && "$BROKER_SYNC_FAILURES" -ge "$MAX_BROKER_SYNC_FAILURES" ]]; then' in text
    assert 'BROKER_SYNC_STATUS=97' in text
    assert 'record_broker_sync_event "abort" "failed" "$BROKER_SYNC_STATUS" "max_consecutive_broker_sync_failures"' in text
    assert 'kill "$LIVE_PID"' in text
    assert "broker_sync_exit_status=${BROKER_SYNC_STATUS}" in text


def test_real_daily_launcher_refuses_uncapped_entry_submits() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'BROKER_MAX_SUBMIT_ORDERS="${BROKER_MAX_SUBMIT_ORDERS:-1}"' in text
    assert "BROKER_MAX_SUBMIT_ORDERS must be a positive integer" in text
    assert "BROKER_MAX_SUBMIT_ORDERS=0 would allow uncapped entry submits" in text
    assert 'refuse_launch "uncapped_broker_submit_orders" "$REFUSAL_MESSAGE"' in text


def test_real_daily_launcher_builds_order_blotter_after_reconciliation() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    recon_pos = text.index("running broker/local reconciliation")
    blotter_pos = text.index("building REAL order blotter")
    check_pos = text.index("running daily REAL output checker")

    assert recon_pos < blotter_pos < check_pos
    assert 'scripts/reconcile_tqqq_broker_vs_local_paper.py \\' in text
    assert '--order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX"' in text
    assert "scripts/build_tqqq_real_order_blotter.py" in text
    assert "order_blotter_exit_status=${BLOTTER_STATUS}" in text
    assert "real_order_blotter_${SESSION_DATE}.csv" in text
