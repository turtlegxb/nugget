#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.check_tqqq_real_kill_switch import DEFAULT_KILL_SWITCH_PATH, build_check as build_kill_switch_check
from scripts.check_tqqq_real_launchd_tick_events import build_check as build_launchd_tick_check
from scripts.check_tqqq_real_launchd_status import build_status as build_launchd_status
from scripts.archive_tqqq_real_daily_evidence_bundle import REQUIRED_FILE_KEYS as EVIDENCE_BUNDLE_REQUIRED_FILE_KEYS
from scripts.manage_tqqq_real_launchd_agent import DEFAULT_AGENT_DIR, DEFAULT_ENV_FILE
from scripts.tqqq_live_config import CURRENT_STRATEGY_DIR, CURRENT_STRATEGY_DIR_NAME, DEFAULT_BROKER_REMARK_PREFIX

NY_TZ = ZoneInfo("America/New_York")
STRATEGY_DIR = CURRENT_STRATEGY_DIR
DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_real_production_readiness"
REPORT_SCHEMA_VERSION = 2
HUMAN_REVIEW_REQUIRED_EVIDENCE_KEYS = [
    "readiness_report_md",
    "launch_preview_report",
    "pretrade_checklist_report",
    "pretrade_checklist_bundle_link_report",
    "preflight_check_report",
    "pre_open_ops_audit_report",
    "manifest_report",
    "daily_check_report",
    "daily_index_report",
    "real_order_blotter_report",
    "reconciliation_report",
    "broker_report",
    "health_check_report",
    "health_report",
    "post_run_ops_audit_report",
    "production_readiness_report",
    "operator_status_report",
    "exit_summary_report",
]

STATIC_REQUIRED_FILES = {
    "operation_manual": STRATEGY_DIR / "daily_live_operations_manual.md",
    "futu_sim_runbook": STRATEGY_DIR / "futu_sim_runbook.md",
    "current_candidate_readme": STRATEGY_DIR / "current_candidate_readme.md",
    "deployment_artifact": STRATEGY_DIR / "futu_live_deployment_artifact.json",
    "model_bundle": STRATEGY_DIR / "futu_live_model_bundle.joblib",
    "real_daily_launcher": ROOT_DIR / "scripts/run_tqqq_daily_futu_real_trade.sh",
    "real_pretrade_checklist": ROOT_DIR / "scripts/run_tqqq_real_pretrade_checklist.py",
    "real_launch_preview": ROOT_DIR / "scripts/preview_tqqq_real_daily_launch.py",
    "real_kill_switch": ROOT_DIR / "scripts/check_tqqq_real_kill_switch.py",
    "real_completed_run_guard": ROOT_DIR / "scripts/check_tqqq_real_completed_run_guard.py",
    "real_partial_outputs_guard": ROOT_DIR / "scripts/check_tqqq_real_partial_outputs_guard.py",
    "real_rerun_archive": ROOT_DIR / "scripts/archive_tqqq_real_rerun_outputs.py",
    "real_preflight_launcher": ROOT_DIR / "scripts/run_tqqq_futu_real_preflight.sh",
    "real_health_launcher": ROOT_DIR / "scripts/run_tqqq_futu_real_health_snapshot.sh",
    "real_emergency_stop_launcher": ROOT_DIR / "scripts/run_tqqq_futu_real_emergency_stop.sh",
    "readiness_checker": ROOT_DIR / "scripts/check_tqqq_live_readiness.py",
    "real_daily_lock_checker": ROOT_DIR / "scripts/check_tqqq_real_daily_lock.py",
    "preflight_checker": ROOT_DIR / "scripts/check_tqqq_futu_real_preflight_outputs.py",
    "broker_health_checker": ROOT_DIR / "scripts/check_tqqq_futu_broker_health_outputs.py",
    "daily_checker": ROOT_DIR / "scripts/check_tqqq_daily_futu_sim_outputs.py",
    "real_order_blotter": ROOT_DIR / "scripts/build_tqqq_real_order_blotter.py",
    "real_daily_status": ROOT_DIR / "scripts/summarize_tqqq_real_daily_status.py",
    "real_evidence_bundle": ROOT_DIR / "scripts/archive_tqqq_real_daily_evidence_bundle.py",
    "real_daily_exit_summary": ROOT_DIR / "scripts/write_tqqq_real_daily_exit_summary.py",
    "real_refusal_report": ROOT_DIR / "scripts/write_tqqq_real_refusal_report.py",
    "real_launchd_manager": ROOT_DIR / "scripts/manage_tqqq_real_launchd_agent.py",
    "real_launchd_status_checker": ROOT_DIR / "scripts/check_tqqq_real_launchd_status.py",
    "real_launchd_tick": ROOT_DIR / "scripts/run_tqqq_real_launchd_tick.sh",
    "real_launchd_tick_event_recorder": ROOT_DIR / "scripts/record_tqqq_real_launchd_tick_event.py",
    "real_launchd_tick_event_checker": ROOT_DIR / "scripts/check_tqqq_real_launchd_tick_events.py",
    "us_market_session_checker": ROOT_DIR / "scripts/check_tqqq_us_market_session.py",
    "real_env_file_permissions_checker": ROOT_DIR / "scripts/check_tqqq_real_env_file_permissions.py",
    "live_feature_builder_parity_audit": ROOT_DIR / "scripts/audit_tqqq_live_feature_builder_parity.py",
    "futu_history_bundle_fetcher": ROOT_DIR / "scripts/fetch_tqqq_futu_1m_bundle.py",
    "futu_training_data_quality_audit": ROOT_DIR / "scripts/audit_tqqq_futu_training_data_quality.py",
    "futu_history_module": ROOT_DIR / "src/nugget/futu_history.py",
    "us_market_calendar_override_example": ROOT_DIR / "config/tqqq_us_market_calendar_overrides.example.json",
    "ops_audit": ROOT_DIR / "scripts/audit_tqqq_real_daily_ops.py",
    "manifest_writer": ROOT_DIR / "scripts/write_tqqq_daily_manifest.py",
    "run_index_writer": ROOT_DIR / "scripts/write_tqqq_daily_run_index.py",
    "broker_reconciliation": ROOT_DIR / "scripts/reconcile_tqqq_broker_vs_local_paper.py",
}

MANUAL_REQUIRED_TEXT = [
    "run_tqqq_daily_futu_real_trade.sh",
    "run_tqqq_real_pretrade_checklist.py",
    "preview_tqqq_real_daily_launch.py",
    "check_tqqq_real_kill_switch.py",
    "REAL_TRADING_DISABLED.json",
    "real_launch_preview_YYYY-MM-DD",
    "real_daily_launch_refusal_YYYY-MM-DD",
    "preflight_fresh_for_pre_open",
    "--max-preflight-age-minutes",
    "calc_logs_YYYY-MM-DD.jsonl",
    "paper_orders_YYYY-MM-DD.csv",
    "futu_real_broker_orders_YYYY-MM-DD.csv",
    "logs/real_runner_YYYY-MM-DD",
    "real_order_blotter_YYYY-MM-DD",
    "submitted_at_utc",
    "broker mutation records",
    "order_record_csv_required_values",
    f"{DEFAULT_BROKER_REMARK_PREFIX}:<exec_order_key>",
    "session_scoping_ok",
    "unscoped_mutation_rows",
    "broker_mutation_records_session_scoped",
    "broker_ledger_mutations_session_scoped",
    "real_order_blotter_session_scoping_ok",
    "local_calc_log_events_present",
    "local_calc_live_signal_engine_ready_present",
    "local_calc_events_session_scoped",
    "local_calc_ready_audit_fields_present",
    "calc_logs_ready_model_bundle_matches_manifest",
    "audit_tqqq_live_feature_builder_parity.py",
    "live_feature_builder_parity_2026-06-05",
    "key_diff_rows=0",
    "--require-live-feature-parity-pass",
    "NUGGET_TQQQ_ALLOW_UNVALIDATED_LIVE_FEATURE_BUILDER",
    "fetch_tqqq_futu_1m_bundle.py",
    "audit_tqqq_futu_training_data_quality.py",
    "tqqq_1m_730d_futu.csv",
    "futu_training_data_quality.json",
    "futu_training_session_coverage.csv",
    "04:00-20:00",
    "cancel_records_session_scoped",
    "ledger_cancel_mutations_session_scoped",
    "cancel_records_attributed",
    "ledger_cancel_mutations_attributed",
    "tqqq_real_emergency_stop",
    "emergency_stop_check",
    "emergency_stop_cancel_results",
    "real_ops_audit_post_run_YYYY-MM-DD",
    "summarize_tqqq_real_daily_status.py",
    "archive_tqqq_real_daily_evidence_bundle.py",
    "real_evidence_bundle_YYYY-MM-DD",
    "archive_tqqq_real_rerun_outputs.py",
    "tqqq_real_rerun_archives",
    "rerun_archive_manifest_YYYY-MM-DD",
    "NUGGET_TQQQ_REAL_ALLOW_NON_TODAY_SESSION",
    "write_tqqq_real_daily_exit_summary.py",
    "write_tqqq_real_refusal_report.py",
    "real_daily_exit_summary_YYYY-MM-DD",
    "status_summary",
    "failure_diagnostics",
    "Failure Diagnostics",
    "final_index_status",
    "final_evidence_bundle_status",
    "terminal index",
    "terminal evidence bundle",
    "manage_tqqq_real_launchd_agent.py",
    "bootstrap-env",
    "check_tqqq_real_launchd_status.py",
    "run_tqqq_real_launchd_tick.sh",
    "record_tqqq_real_launchd_tick_event.py",
    "check_tqqq_real_launchd_tick_events.py",
    "real_launchd_tick_events_YYYY-MM-DD",
    "NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=0",
    "NUGGET_TQQQ_REAL_LAUNCHD_AGENT_DIR",
    "NUGGET_TQQQ_REAL_LAUNCHD_RENDERED_AGENT_DIR",
    "LaunchAgent plist",
    "check_tqqq_us_market_session.py",
    "check_tqqq_real_env_file_permissions.py",
    "tqqq_us_market_calendar_overrides.json",
    "com.nugget.tqqq.real-daily",
    "futu_real_broker_health_check_YYYY-MM-DD",
    "account_matches_expected",
    "real_account_matches_expected",
    "--require-flat",
    "NUGGET_TQQQ_REAL_HEALTH_REQUIRE_FLAT",
    "no_tqqq_position_when_flat_required",
    "no_tqqq_open_orders_when_flat_required",
    ".real_daily_run.lock",
    "MAX_BROKER_SYNC_FAILURES",
    "BROKER_MAX_SUBMIT_ORDERS",
    "uncapped entry submit",
    "REAL Emergency Stop",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only production-readiness audit for the current TQQQ REAL daily trading system."
    )
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--readiness-report", type=Path)
    parser.add_argument("--pretrade-checklist", type=Path)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--health-report", type=Path)
    parser.add_argument("--pre-open-audit", type=Path)
    parser.add_argument("--post-run-audit", type=Path)
    parser.add_argument("--daily-index", type=Path)
    parser.add_argument("--lock-dir", type=Path)
    parser.add_argument("--kill-switch-path", type=Path, default=DEFAULT_KILL_SWITCH_PATH)
    parser.add_argument("--launchd-out-root", type=Path, default=ROOT_DIR / "data/live/tqqq_launchd")
    parser.add_argument("--launchd-agent-dir", type=Path, default=DEFAULT_AGENT_DIR)
    parser.add_argument("--launchd-env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--allow-active-lock-pid", type=int, default=0)
    return parser.parse_args()


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def read_json(path: Path) -> tuple[dict[str, Any], str]:
    if not path.exists():
        return {}, "missing"
    if path.stat().st_size == 0:
        return {}, "empty"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, f"unreadable: {exc}"
    if not isinstance(value, dict):
        return {}, "not_json_object"
    return value, "ok"


def add_check(
    checks: list[dict[str, Any]],
    name: str,
    status: str,
    detail: str,
    *,
    required: bool = True,
    evidence_path: Path | None = None,
) -> None:
    checks.append(
        {
            "name": name,
            "status": status,
            "required": bool(required),
            "detail": detail,
            "evidence_path": str(evidence_path) if evidence_path else "",
        }
    )


def pass_fail(value: bool) -> str:
    return "pass" if value else "fail"


def build_audit(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    out_dir = resolve(args.out_dir, Path(args.out_root) / session_date)
    readiness_path = resolve(
        args.readiness_report,
        ROOT_DIR / "data/live/tqqq_readiness" / session_date / f"readiness_real_{session_date}.json",
    )
    pretrade_checklist_path = resolve(
        getattr(args, "pretrade_checklist", None),
        ROOT_DIR
        / "data/live/tqqq_real_pretrade_checklist"
        / session_date
        / f"real_pretrade_checklist_{session_date}.json",
    )
    preflight_path = resolve(
        args.preflight_report,
        ROOT_DIR / "data/live/tqqq_real_preflight" / session_date / f"real_preflight_check_{session_date}.json",
    )
    health_path = resolve(
        args.health_report,
        ROOT_DIR / "data/live/tqqq_real_health_snapshot" / session_date / f"futu_real_broker_health_check_{session_date}.json",
    )
    pre_open_audit_path = resolve(
        args.pre_open_audit,
        ROOT_DIR / "data/live/tqqq_real_ops_audit" / session_date / f"real_ops_audit_pre_open_{session_date}.json",
    )
    post_run_audit_path = resolve(
        args.post_run_audit,
        ROOT_DIR / "data/live/tqqq_real_ops_audit" / session_date / f"real_ops_audit_post_run_{session_date}.json",
    )
    daily_index_path = resolve(
        args.daily_index,
        ROOT_DIR / "data/live/tqqq_futu_real_trade" / session_date / f"daily_run_index_{session_date}.json",
    )
    lock_dir = resolve(
        args.lock_dir,
        ROOT_DIR / "data/live/tqqq_futu_real_trade" / session_date / ".real_daily_run.lock",
    )
    kill_switch_path = resolve(getattr(args, "kill_switch_path", None), DEFAULT_KILL_SWITCH_PATH)
    launchd_out_root = resolve(getattr(args, "launchd_out_root", None), ROOT_DIR / "data/live/tqqq_launchd")
    launchd_agent_dir = resolve(getattr(args, "launchd_agent_dir", None), DEFAULT_AGENT_DIR)
    launchd_env_file = resolve(getattr(args, "launchd_env_file", None), DEFAULT_ENV_FILE)

    checks: list[dict[str, Any]] = []
    audit_static_files(checks)
    audit_manual_text(checks)
    audit_evidence_bundle_required_human_review_reports(checks)
    audit_real_launcher_text(checks)
    audit_real_launch_preview_text(checks)
    audit_real_launchd_tick_text(checks)
    audit_real_preflight_launcher_text(checks)
    audit_real_health_launcher_text(checks)
    audit_real_emergency_stop_launcher_text(checks)
    audit_real_manual_entry_session_date_guards(checks)
    audit_kill_switch_clear(checks, kill_switch_path)
    audit_launchd_status(checks, launchd_agent_dir, launchd_env_file)
    audit_launchd_tick_events(checks, session_date, launchd_out_root)

    readiness, readiness_state = read_json(readiness_path)
    pretrade_checklist, pretrade_checklist_state = read_json(pretrade_checklist_path)
    preflight, preflight_state = read_json(preflight_path)
    health, health_state = read_json(health_path)
    pre_open_audit, pre_open_state = read_json(pre_open_audit_path)
    post_run_audit, post_run_state = read_json(post_run_audit_path)
    daily_index, daily_index_state = read_json(daily_index_path)

    audit_report_passed(checks, "real_readiness", readiness_path, readiness, readiness_state, expected={"mode": "real"})
    audit_pretrade_checklist(checks, pretrade_checklist_path, pretrade_checklist, pretrade_checklist_state)
    audit_report_passed(checks, "real_preflight", preflight_path, preflight, preflight_state)
    audit_report_passed(
        checks,
        "real_health",
        health_path,
        health,
        health_state,
        expected={"broker_prefix": "futu_real", "require_flat": "True"},
    )
    audit_lock_clear(checks, lock_dir, allow_active_lock_pid=int(args.allow_active_lock_pid or 0))
    audit_decision_report(checks, "pre_open_ops_audit", pre_open_audit_path, pre_open_audit, pre_open_state, require=True)
    audit_decision_report(checks, "post_run_ops_audit", post_run_audit_path, post_run_audit, post_run_state, require=True)
    audit_daily_index(checks, daily_index_path, daily_index, daily_index_state)
    audit_account_consistency(checks, preflight, health, daily_index)

    missing = [item for item in checks if item["required"] and item["status"] == "missing"]
    failed = [item for item in checks if item["required"] and item["status"] == "fail"]
    if failed:
        decision = "NO_GO"
    elif missing:
        decision = "NEEDS_EVIDENCE"
    else:
        decision = "READY_FOR_REAL_DAILY"

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "decision": decision,
        "out_dir": str(out_dir),
        "summary": {
            "required_checks": int(sum(1 for item in checks if item["required"])),
            "required_passed": int(sum(1 for item in checks if item["required"] and item["status"] == "pass")),
            "missing_evidence": int(len(missing)),
            "failed_blockers": int(len(failed)),
        },
        "blockers": summarize_items(failed),
        "missing_evidence": summarize_items(missing),
        "next_actions": next_actions(missing, failed, session_date),
        "evidence": {
            "readiness_report": str(readiness_path),
            "pretrade_checklist": str(pretrade_checklist_path),
            "preflight_report": str(preflight_path),
            "health_report": str(health_path),
            "pre_open_audit": str(pre_open_audit_path),
            "post_run_audit": str(post_run_audit_path),
            "daily_index": str(daily_index_path),
            "lock_dir": str(lock_dir),
            "kill_switch": str(kill_switch_path),
            "launchd_status": str(launchd_agent_dir / "com.nugget.tqqq.real-daily.plist"),
            "launchd_tick_events": str(launchd_out_root / f"real_launchd_tick_events_{session_date}.jsonl"),
        },
        "checks": checks,
    }


def audit_static_files(checks: list[dict[str, Any]]) -> None:
    for name, path in STATIC_REQUIRED_FILES.items():
        exists = path.exists() and path.stat().st_size > 0
        add_check(
            checks,
            f"static_file:{name}",
            pass_fail(exists),
            f"exists={path.exists()} size={path.stat().st_size if path.exists() else 0}",
            evidence_path=path,
        )


def audit_manual_text(checks: list[dict[str, Any]]) -> None:
    manual = STATIC_REQUIRED_FILES["operation_manual"]
    if not manual.exists():
        for token in MANUAL_REQUIRED_TEXT:
            add_check(checks, f"manual_mentions:{token}", "fail", "manual missing", evidence_path=manual)
        return
    text = manual.read_text(encoding="utf-8", errors="replace")
    for token in MANUAL_REQUIRED_TEXT:
        add_check(
            checks,
            f"manual_mentions:{token}",
            pass_fail(token in text),
            "present" if token in text else "missing",
            evidence_path=manual,
        )


def audit_evidence_bundle_required_human_review_reports(checks: list[dict[str, Any]]) -> None:
    missing = missing_required_human_review_report_keys(set(EVIDENCE_BUNDLE_REQUIRED_FILE_KEYS))
    add_check(
        checks,
        "real_evidence_bundle_required_human_review_reports",
        pass_fail(not missing),
        "missing=" + ",".join(missing) if missing else "present",
        evidence_path=STATIC_REQUIRED_FILES["real_evidence_bundle"],
    )


def missing_required_human_review_report_keys(required_keys: set[str]) -> list[str]:
    return [key for key in HUMAN_REVIEW_REQUIRED_EVIDENCE_KEYS if key not in required_keys]


def audit_real_launcher_text(checks: list[dict[str, Any]]) -> None:
    launcher = STATIC_REQUIRED_FILES["real_daily_launcher"]
    if not launcher.exists():
        add_check(checks, "real_launcher_single_instance_lock", "fail", "launcher missing", evidence_path=launcher)
        return
    text = launcher.read_text(encoding="utf-8", errors="replace")
    required = [
        'LOCK_DIR="${OUT_DIR}/.real_daily_run.lock"',
        'if mkdir "$LOCK_DIR"',
        "trap cleanup EXIT",
        'rm -rf "$LOCK_DIR"',
        "check_tqqq_real_completed_run_guard.py",
        "check_tqqq_real_partial_outputs_guard.py",
        "COMPLETED_GUARD_ARGS=(",
        "PARTIAL_GUARD_ARGS=(",
        'READINESS_ROOT="${NUGGET_TQQQ_READINESS_ROOT:-data/live/tqqq_readiness}"',
        'LAUNCH_PREVIEW_ROOT="${NUGGET_TQQQ_REAL_LAUNCH_PREVIEW_ROOT:-data/live/tqqq_real_launch_preview}"',
        'PRETRADE_ROOT="${NUGGET_TQQQ_REAL_PRETRADE_ROOT:-data/live/tqqq_real_pretrade_checklist}"',
        'OPS_AUDIT_ROOT="${NUGGET_TQQQ_REAL_OPS_AUDIT_ROOT:-data/live/tqqq_real_ops_audit}"',
        'PRODUCTION_ROOT="${NUGGET_TQQQ_REAL_PRODUCTION_ROOT:-data/live/tqqq_real_production_readiness}"',
        'STATUS_ROOT="${NUGGET_TQQQ_REAL_STATUS_ROOT:-data/live/tqqq_real_daily_status}"',
        'EVIDENCE_ROOT="${NUGGET_TQQQ_REAL_EVIDENCE_ROOT:-data/live/tqqq_real_evidence_bundle}"',
        'LAUNCHD_OUT_ROOT="${NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT:-data/live/tqqq_launchd}"',
        'LAUNCHD_RENDERED_AGENT_DIR="${NUGGET_TQQQ_REAL_LAUNCHD_RENDERED_AGENT_DIR:-data/live/tqqq_launchd}"',
        'LAUNCHD_INSTALLED_AGENT_DIR="${NUGGET_TQQQ_REAL_LAUNCHD_AGENT_DIR:-${HOME}/Library/LaunchAgents}"',
        'LAUNCHD_ENV_FILE="${NUGGET_TQQQ_REAL_ENV_FILE:-${ROOT_DIR}/config/tqqq_real_launchd.env}"',
        'KILL_SWITCH_PATH="${NUGGET_TQQQ_REAL_KILL_SWITCH_PATH:-data/live/tqqq_real_kill_switch/REAL_TRADING_DISABLED.json}"',
        '--launch-preview-root "$LAUNCH_PREVIEW_ROOT"',
        '--readiness-root "$READINESS_ROOT"',
        '--pretrade-root "$PRETRADE_ROOT"',
        '--preflight-root "$PREFLIGHT_OUT_ROOT"',
        '--health-root "$HEALTH_OUT_ROOT"',
        '--ops-audit-root "$OPS_AUDIT_ROOT"',
        '--production-root "$PRODUCTION_ROOT"',
        '--status-root "$STATUS_ROOT"',
        '--evidence-root "$EVIDENCE_ROOT"',
        '--launchd-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR"',
        '--launchd-env-file "$LAUNCHD_ENV_FILE"',
        '--installed-launchd-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR"',
        "refresh_launch_refusal_evidence()",
        "refreshing REAL operator status/evidence after launch refusal",
        'TODAY_ET="$(TZ=America/New_York date +%F)"',
        "Use the current New York session date for REAL daily trading.",
        "check_tqqq_us_market_session.py",
        "--fail-if-closed",
        "NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE",
        "NUGGET_TQQQ_REAL_AUTO_EARLY_CLOSE_DURATION",
        "NUGGET_US_MARKET_RECOMMENDED_DURATION_SECONDS",
        "NUGGET_TQQQ_REAL_RERUN_ALLOWED=1",
        "NUGGET_TQQQ_REAL_PARTIAL_RERUN_ALLOWED=1",
        "archive_tqqq_real_rerun_outputs.py",
        "archiving existing REAL daily outputs before supervised rerun",
        '--archive-root "$RERUN_ARCHIVE_ROOT"',
        '--rerun-archive-root "$RERUN_ARCHIVE_ROOT"',
        "check_tqqq_real_kill_switch.py",
        "preview_tqqq_real_daily_launch.py",
        '--current-run-log "$RUN_LOG"',
        "finalize_early_failure()",
        "early_failure_stage=${stage}",
        "writing early daily run index after ${stage} failure",
        "running early REAL production readiness audit after ${stage} failure",
        "running early REAL daily operator status after ${stage} failure",
        "writing early REAL daily evidence bundle after ${stage} failure",
        "writing early REAL daily exit summary after ${stage} failure",
        "refreshing early daily run index after exit summary",
        "refreshing early REAL daily evidence bundle after exit summary",
        "refreshing early REAL daily exit summary after finalizers",
        "refreshing early daily run index after final exit summary",
        "refreshing early REAL daily evidence bundle after final exit summary",
        "early_terminal_index_exit_status=${EARLY_TERMINAL_INDEX_STATUS}",
        "early_terminal_evidence_bundle_exit_status=${EARLY_TERMINAL_EVIDENCE_STATUS}",
        "--launch-preview-status",
        "--readiness-status",
        "--preflight-status",
        "--preflight-check-status",
        "--pre-open-ops-audit-status",
        "--deployment-artifact-status",
        "--model-bundle-status",
        "--manifest-status",
        "--operator-status-root",
        "--evidence-bundle-root",
        f'STRATEGY_DIR="data/research/{CURRENT_STRATEGY_DIR_NAME}"',
        'LIVE_FEATURE_PARITY_REPORT="${NUGGET_TQQQ_LIVE_FEATURE_PARITY_REPORT:-${STRATEGY_DIR}/live_feature_builder_parity_audit/live_feature_builder_parity_2026-06-05.json}"',
        "--require-live-feature-parity-pass",
        "NUGGET_TQQQ_ALLOW_UNVALIDATED_LIVE_FEATURE_BUILDER",
        '--exit-summary "$OUT_DIR/real_daily_exit_summary_${SESSION_DATE}.json"',
        'finalize_early_failure "launch_preview" "$LAUNCH_PREVIEW_STATUS"',
        'finalize_early_failure "readiness" "$READINESS_STATUS"',
        'finalize_early_failure "preflight" "$PREFLIGHT_STATUS"',
        'finalize_early_failure "preflight_checker" "$PREFLIGHT_CHECK_STATUS"',
        'finalize_early_failure "pre_open_ops_audit" "$PRE_OPEN_OPS_AUDIT_STATUS"',
        'finalize_early_failure "deployment_artifact" "$DEPLOYMENT_ARTIFACT_STATUS"',
        'finalize_early_failure "model_bundle" "$MODEL_BUNDLE_STATUS"',
        'finalize_early_failure "manifest" "$MANIFEST_STATUS"',
        "build_tqqq_real_order_blotter.py",
        "write_tqqq_real_daily_exit_summary.py",
        '--launchd-rendered-agent-dir "$LAUNCHD_RENDERED_AGENT_DIR"',
        '--launchd-installed-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR"',
        '--kill-switch-path "$KILL_SWITCH_PATH"',
        '--max-broker-sync-failures "$MAX_BROKER_SYNC_FAILURES"',
        "FINAL_INDEX_STATUS=0",
        "FINAL_EVIDENCE_BUNDLE_STATUS=0",
        "FINAL_EXIT_SUMMARY_STATUS=0",
        "TERMINAL_INDEX_STATUS=0",
        "TERMINAL_EVIDENCE_BUNDLE_STATUS=0",
        "--final-index-status",
        "--final-evidence-bundle-status",
        "refreshing REAL daily exit summary after finalizers",
        "refreshing daily run index after final exit summary",
        "refreshing REAL daily evidence bundle after final exit summary",
        "--require-flat",
        '--expected-acc-id "$FUTU_ACC_ID"',
    ]
    missing = [item for item in required if item not in text]
    add_check(
        checks,
        "real_launcher_single_instance_lock",
        pass_fail(not missing),
        "missing=" + ",".join(missing) if missing else "present",
        evidence_path=launcher,
    )
    broker_failure_fuse_required = [
        'MAX_BROKER_SYNC_FAILURES="${MAX_BROKER_SYNC_FAILURES:-3}"',
        "BROKER_SYNC_FAILURES=0",
        "BROKER_SYNC_STATUS=97",
        "max_consecutive_broker_sync_failures",
        'kill "$LIVE_PID"',
        "broker_sync_exit_status=${BROKER_SYNC_STATUS}",
    ]
    missing_fuse = [item for item in broker_failure_fuse_required if item not in text]
    add_check(
        checks,
        "real_launcher_broker_sync_failure_fuse",
        pass_fail(not missing_fuse),
        "missing=" + ",".join(missing_fuse) if missing_fuse else "present",
        evidence_path=launcher,
    )
    submit_cap_required = [
        'BROKER_MAX_SUBMIT_ORDERS="${BROKER_MAX_SUBMIT_ORDERS:-1}"',
        "BROKER_MAX_SUBMIT_ORDERS must be a positive integer",
        "BROKER_MAX_SUBMIT_ORDERS=0 would allow uncapped entry submits",
        'refuse_launch "uncapped_broker_submit_orders" "$REFUSAL_MESSAGE"',
        '--broker-max-submit-orders "$BROKER_MAX_SUBMIT_ORDERS"',
        '--max-submit-orders "$BROKER_MAX_SUBMIT_ORDERS"',
    ]
    missing_submit_cap = [item for item in submit_cap_required if item not in text]
    add_check(
        checks,
        "real_launcher_entry_submit_cap_gate",
        pass_fail(not missing_submit_cap),
        "missing=" + ",".join(missing_submit_cap) if missing_submit_cap else "present",
        evidence_path=launcher,
    )


def audit_real_launch_preview_text(checks: list[dict[str, Any]]) -> None:
    preview = STATIC_REQUIRED_FILES["real_launch_preview"]
    if not preview.exists():
        add_check(checks, "real_launch_preview_entry_submit_cap_gate", "fail", "preview missing", evidence_path=preview)
        return
    text = preview.read_text(encoding="utf-8", errors="replace")
    required = [
        'env.get("BROKER_MAX_SUBMIT_ORDERS", "1")',
        "broker_max_submit_orders_positive",
        "BROKER_MAX_SUBMIT_ORDERS={submit_cap}",
        "export BROKER_MAX_SUBMIT_ORDERS=1",
    ]
    missing = [item for item in required if item not in text]
    add_check(
        checks,
        "real_launch_preview_entry_submit_cap_gate",
        pass_fail(not missing),
        "missing=" + ",".join(missing) if missing else "present",
        evidence_path=preview,
    )


def audit_real_launchd_tick_text(checks: list[dict[str, Any]]) -> None:
    tick = STATIC_REQUIRED_FILES["real_launchd_tick"]
    if not tick.exists():
        add_check(checks, "real_launchd_tick_market_calendar_guard", "fail", "launchd tick missing", evidence_path=tick)
        return
    text = tick.read_text(encoding="utf-8", errors="replace")
    required = [
        "MARKET_SESSION_ARGS=(",
        "check_tqqq_us_market_session.py",
        "--fail-if-closed",
        "NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE",
        '--override-file "$NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE"',
        "NUGGET_TQQQ_REAL_AUTO_EARLY_CLOSE_DURATION",
        "NUGGET_US_MARKET_RECOMMENDED_DURATION_SECONDS",
        'LAUNCHD_AGENT_DIR="${NUGGET_TQQQ_REAL_LAUNCHD_AGENT_DIR:-${HOME}/Library/LaunchAgents}"',
        '--launchd-agent-dir "$LAUNCHD_AGENT_DIR"',
        '--launchd-env-file "$ENV_FILE"',
        "FAILED_REAL_GATES=()",
        "BROKER_MAX_SUBMIT_ORDERS",
        'record_tick_event "real_gate_failed" "REFUSE"',
        'record_tick_event "market_closed" "SKIP"',
        'record_tick_event "market_calendar_error" "REFUSE"',
        'record_tick_event_required "launching_real_daily"',
        'record_tick_event "real_daily_runner_finished" "COMPLETE"',
        'record_tick_event "real_daily_runner_finished" "EXIT_NONZERO"',
        'exit "$REAL_DAILY_STATUS"',
    ]
    missing = [item for item in required if item not in text]
    add_check(
        checks,
        "real_launchd_tick_market_calendar_guard",
        pass_fail(not missing),
        "missing=" + ",".join(missing) if missing else "present",
        evidence_path=tick,
    )


def audit_real_preflight_launcher_text(checks: list[dict[str, Any]]) -> None:
    launcher = STATIC_REQUIRED_FILES["real_preflight_launcher"]
    if not launcher.exists():
        add_check(checks, "real_preflight_launcher_explicit_account_gate", "fail", "launcher missing", evidence_path=launcher)
        return
    text = launcher.read_text(encoding="utf-8", errors="replace")
    required = [
        'if [[ -z "${FUTU_ACC_ID:-}" || "${FUTU_ACC_ID:-0}" == "0" ]]; then',
        "Refusing REAL preflight: set FUTU_ACC_ID",
        "refresh_preflight_refusal_evidence()",
        "refresh_preflight_success_evidence()",
        "refreshing REAL operator status/evidence after ${context}",
        '--acc-id "$FUTU_ACC_ID"',
        '--expected-acc-id "$FUTU_ACC_ID"',
    ]
    missing = [item for item in required if item not in text]
    add_check(
        checks,
        "real_preflight_launcher_explicit_account_gate",
        pass_fail(not missing),
        "missing=" + ",".join(missing) if missing else "present",
        evidence_path=launcher,
    )


def audit_real_health_launcher_text(checks: list[dict[str, Any]]) -> None:
    launcher = STATIC_REQUIRED_FILES["real_health_launcher"]
    if not launcher.exists():
        add_check(checks, "real_health_launcher_expected_account_gate", "fail", "launcher missing", evidence_path=launcher)
        return
    text = launcher.read_text(encoding="utf-8", errors="replace")
    required = [
        'if [[ -z "${FUTU_ACC_ID:-}" || "${FUTU_ACC_ID:-0}" == "0" ]]; then',
        "Refusing REAL health snapshot: set FUTU_ACC_ID",
        "refresh_health_refusal_evidence()",
        "refresh_health_success_evidence()",
        "refreshing REAL operator status/evidence after ${context}",
        '--acc-id "$FUTU_ACC_ID"',
        '--expected-acc-id "$FUTU_ACC_ID"',
    ]
    missing = [item for item in required if item not in text]
    add_check(
        checks,
        "real_health_launcher_expected_account_gate",
        pass_fail(not missing),
        "missing=" + ",".join(missing) if missing else "present",
        evidence_path=launcher,
    )


def audit_real_emergency_stop_launcher_text(checks: list[dict[str, Any]]) -> None:
    launcher = STATIC_REQUIRED_FILES["real_emergency_stop_launcher"]
    if not launcher.exists():
        add_check(checks, "real_emergency_stop_launcher_expected_account_gate", "fail", "launcher missing", evidence_path=launcher)
        return
    text = launcher.read_text(encoding="utf-8", errors="replace")
    required = [
        'if [[ -z "${FUTU_ACC_ID:-}" || "${FUTU_ACC_ID:-0}" == "0" ]]; then',
        "Refusing REAL emergency stop: set FUTU_ACC_ID",
        '--acc-id "$FUTU_ACC_ID"',
        '--expected-acc-id "$FUTU_ACC_ID"',
        "refresh_emergency_operator_evidence()",
        "refreshing REAL operator status/evidence after emergency stop",
        '--emergency-out-dir "$OUT_DIR"',
    ]
    missing = [item for item in required if item not in text]
    add_check(
        checks,
        "real_emergency_stop_launcher_expected_account_gate",
        pass_fail(not missing),
        "missing=" + ",".join(missing) if missing else "present",
        evidence_path=launcher,
    )


def audit_real_manual_entry_session_date_guards(checks: list[dict[str, Any]]) -> None:
    required = [
        'TODAY_ET="$(TZ=America/New_York date +%F)"',
        "NUGGET_TQQQ_REAL_ALLOW_NON_TODAY_SESSION",
        "not America/New_York today",
    ]
    scripts = {
        "preflight": STATIC_REQUIRED_FILES["real_preflight_launcher"],
        "health": STATIC_REQUIRED_FILES["real_health_launcher"],
        "emergency": STATIC_REQUIRED_FILES["real_emergency_stop_launcher"],
    }
    missing: list[str] = []
    evidence_path = STATIC_REQUIRED_FILES["real_daily_launcher"]
    for label, path in scripts.items():
        evidence_path = path
        if not path.exists():
            missing.append(f"{label}:missing_script")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in required:
            if token not in text:
                missing.append(f"{label}:{token}")
    add_check(
        checks,
        "real_manual_entry_session_date_guards",
        pass_fail(not missing),
        "missing=" + ",".join(missing) if missing else "present",
        evidence_path=evidence_path,
    )


def audit_lock_clear(checks: list[dict[str, Any]], lock_dir: Path, *, allow_active_lock_pid: int = 0) -> None:
    metadata_path = lock_dir / "metadata.json"
    metadata, state = read_json(metadata_path)
    detail = f"exists={lock_dir.exists()}"
    if metadata:
        detail += f" metadata={metadata}"
    elif lock_dir.exists():
        detail += f" metadata_state={state}"
    allowed_self_lock = False
    if lock_dir.exists() and allow_active_lock_pid > 0 and metadata:
        try:
            lock_pid = int(metadata.get("pid", 0) or 0)
        except (TypeError, ValueError):
            lock_pid = 0
        allowed_self_lock = lock_pid == allow_active_lock_pid and is_pid_alive(lock_pid)
        if allowed_self_lock:
            detail += " allowed_active_lock_pid=true"
    add_check(
        checks,
        "real_daily_lock_clear",
        pass_fail(not lock_dir.exists() or allowed_self_lock),
        detail,
        evidence_path=lock_dir,
    )


def audit_kill_switch_clear(checks: list[dict[str, Any]], kill_switch_path: Path) -> None:
    report = build_kill_switch_check(kill_switch_path)
    add_check(
        checks,
        "real_kill_switch_clear",
        pass_fail(bool(report.get("passed"))),
        f"decision={report.get('decision')} path={report.get('kill_switch_path')} state={report.get('state')}",
        evidence_path=kill_switch_path,
    )


def audit_launchd_tick_events(checks: list[dict[str, Any]], session_date: str, out_root: Path) -> None:
    report = build_launchd_tick_check(
        argparse.Namespace(
            session_date=session_date,
            out_root=out_root,
            events_jsonl=None,
            latest_json=None,
            require_event=False,
            allow_refuse=False,
        )
    )
    event_log = out_root / f"real_launchd_tick_events_{session_date}.jsonl"
    latest = report.get("summary", {}).get("last_event", {}) if isinstance(report.get("summary"), dict) else {}
    event_count = int((report.get("summary") or {}).get("event_count", 0) or 0)
    add_check(
        checks,
        "real_launchd_tick_events_seen",
        "pass" if event_count > 0 else "missing",
        f"event_count={event_count}",
        required=False,
        evidence_path=event_log,
    )
    if event_count > 0 or report.get("failed_checks"):
        add_check(
            checks,
            "real_launchd_tick_latest_ok",
            pass_fail(bool(report.get("passed"))),
            f"decision={latest.get('decision', '')} event={latest.get('event', '')} failed={','.join(report.get('failed_checks', []))}",
            required=False,
            evidence_path=event_log,
        )


def audit_launchd_status(checks: list[dict[str, Any]], agent_dir: Path, env_file: Path) -> dict[str, Any]:
    report = build_launchd_status(
        argparse.Namespace(
            label="com.nugget.tqqq.real-daily",
            agent_dir=agent_dir,
            env_file=env_file,
            expected_interval_seconds=300,
            require_installed=False,
            require_env_file=False,
            require_loaded=False,
            skip_launchctl=True,
        )
    )
    plist_path = Path(str(report.get("plist_path", "")))
    env_summary = report.get("env_gate_summary", {}) if isinstance(report.get("env_gate_summary"), dict) else {}
    launchd_disabled = (
        env_summary.get("launchd_disabled", {})
        if isinstance(env_summary.get("launchd_disabled"), dict)
        else {}
    )
    enabled_for_launch = bool(launchd_disabled.get("enabled_for_launch", False))
    add_check(
        checks,
        "real_launchd_status",
        "pass" if report.get("decision") == "INSTALLED_OK" else "missing" if report.get("decision") == "NOT_INSTALLED" else "fail",
        f"decision={report.get('decision')} failed={','.join(report.get('failed_checks', []))}",
        required=False,
        evidence_path=plist_path,
    )
    if enabled_for_launch:
        ready = bool(env_summary.get("ready_for_real_launch", False))
        failed_gates = ",".join(str(item) for item in env_summary.get("failed_real_gates", []) or [])
        add_check(
            checks,
            "real_launchd_env_ready_when_enabled",
            pass_fail(ready),
            "ready" if ready else f"failed_gates={failed_gates}",
            evidence_path=env_file,
        )
        installed_ok = report.get("decision") == "INSTALLED_OK" and bool(report.get("passed"))
        status = "pass" if installed_ok else "missing" if report.get("decision") == "NOT_INSTALLED" else "fail"
        add_check(
            checks,
            "real_launchd_installed_when_enabled",
            status,
            f"decision={report.get('decision')} failed={','.join(report.get('failed_checks', []))}",
            evidence_path=plist_path,
        )
    return report


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def audit_pretrade_checklist(
    checks: list[dict[str, Any]],
    path: Path,
    report: dict[str, Any],
    state: str,
) -> None:
    add_check(checks, "real_pretrade_checklist_exists", "pass" if state == "ok" else "missing", state, evidence_path=path)
    if state != "ok":
        return
    allowed_decisions = {"READY_FOR_BROKER_PREFLIGHT", "READY_FOR_REAL_DAILY_START", "DAY_COMPLETE"}
    add_check(
        checks,
        "real_pretrade_checklist_passed",
        pass_fail(bool(report.get("passed"))),
        str(report.get("passed")),
        evidence_path=path,
    )
    add_check(
        checks,
        "real_pretrade_checklist_decision",
        pass_fail(str(report.get("decision", "")) in allowed_decisions),
        str(report.get("decision", "")),
        evidence_path=path,
    )
    add_check(
        checks,
        "real_pretrade_checklist_no_broker_calls",
        pass_fail(report.get("broker_calls_executed") is False),
        str(report.get("broker_calls_executed")),
        evidence_path=path,
    )


def audit_report_passed(
    checks: list[dict[str, Any]],
    name: str,
    path: Path,
    report: dict[str, Any],
    state: str,
    *,
    expected: dict[str, str] | None = None,
) -> None:
    add_check(checks, f"{name}_exists", "pass" if state == "ok" else "missing", state, evidence_path=path)
    if state != "ok":
        return
    add_check(
        checks,
        f"{name}_passed",
        pass_fail(bool(report.get("passed"))),
        str(report.get("passed")),
        evidence_path=path,
    )
    for key, expected_value in (expected or {}).items():
        add_check(
            checks,
            f"{name}_{key}",
            pass_fail(str(report.get(key, "")) == str(expected_value)),
            str(report.get(key, "")),
            evidence_path=path,
        )


def audit_decision_report(
    checks: list[dict[str, Any]],
    name: str,
    path: Path,
    report: dict[str, Any],
    state: str,
    *,
    require: bool,
) -> None:
    add_check(checks, f"{name}_exists", "pass" if state == "ok" else "missing", state, required=require, evidence_path=path)
    if state != "ok":
        return
    add_check(
        checks,
        f"{name}_go",
        pass_fail(str(report.get("decision", "")) in {"GO", "READY_FOR_REAL_DAILY"}),
        str(report.get("decision", "")),
        required=require,
        evidence_path=path,
    )


def audit_daily_index(checks: list[dict[str, Any]], path: Path, index: dict[str, Any], state: str) -> None:
    add_check(checks, "daily_index_exists", "pass" if state == "ok" else "missing", state, evidence_path=path)
    if state != "ok":
        return
    add_check(checks, "daily_index_status_pass", pass_fail(index.get("status") == "PASS"), str(index.get("status")), evidence_path=path)
    failed_index_checks = index.get("failed_index_checks", [])
    add_check(
        checks,
        "daily_index_failed_index_checks_empty",
        pass_fail(isinstance(failed_index_checks, list) and len(failed_index_checks) == 0),
        f"count={len(failed_index_checks) if isinstance(failed_index_checks, list) else 'invalid'}",
        evidence_path=path,
    )
    add_check(
        checks,
        "daily_index_calc_logs_recorded",
        pass_fail(int((index.get("counts") or {}).get("calc_log_rows", 0) or 0) > 0),
        str((index.get("counts") or {}).get("calc_log_rows", 0)),
        evidence_path=path,
    )
    add_check(
        checks,
        "daily_index_local_orders_indexed",
        pass_fail("local_orders" in (index.get("files") or {})),
        "present" if "local_orders" in (index.get("files") or {}) else "missing",
        evidence_path=path,
    )
    add_check(
        checks,
        "daily_index_broker_orders_indexed",
        pass_fail("broker_orders" in (index.get("files") or {})),
        "present" if "broker_orders" in (index.get("files") or {}) else "missing",
        evidence_path=path,
    )
    files = index.get("files", {}) if isinstance(index.get("files"), dict) else {}
    for key in [
        "run_log",
        "calc_logs",
        "local_orders",
        "real_order_blotter_csv",
        "real_order_blotter_json",
        "broker_orders",
        "broker_submit_results",
        "broker_exit_submit_results",
    ]:
        payload = files.get(key, {}) if isinstance(files.get(key), dict) else {}
        sha256 = str(payload.get("sha256", ""))
        add_check(
            checks,
            f"daily_index_file_hash:{key}",
            pass_fail(len(sha256) == 64),
            f"sha256={sha256}",
            evidence_path=path,
        )


def audit_account_consistency(
    checks: list[dict[str, Any]],
    preflight: dict[str, Any],
    health: dict[str, Any],
    daily_index: dict[str, Any],
) -> None:
    preflight_acc = account_id(preflight.get("summary", {}))
    health_acc = account_id(health.get("summary", {}))
    broker_summary = daily_index.get("broker_summary", {}) if isinstance(daily_index.get("broker_summary"), dict) else {}
    broker_acc = account_id(broker_summary)
    if not preflight and not health and not daily_index:
        add_check(checks, "real_account_consistency", "missing", "no dynamic account evidence")
        return
    add_check(
        checks,
        "real_account_consistency",
        pass_fail(preflight_acc > 0 and health_acc > 0 and broker_acc > 0 and preflight_acc == health_acc == broker_acc),
        f"preflight={preflight_acc} health={health_acc} broker={broker_acc}",
    )


def account_id(summary: Any) -> int:
    if not isinstance(summary, dict):
        return 0
    account = summary.get("account", {}) if isinstance(summary.get("account"), dict) else {}
    try:
        return int(account.get("acc_id", 0) or 0)
    except (TypeError, ValueError):
        return 0


def summarize_items(items: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"name": str(item["name"]), "detail": str(item["detail"]), "evidence_path": str(item.get("evidence_path", ""))}
        for item in items
    ]


def next_actions(missing: list[dict[str, Any]], failed: list[dict[str, Any]], session_date: str) -> list[str]:
    names = {str(item["name"]) for item in missing + failed}
    actions: list[str] = []
    if any(name.startswith("real_readiness") for name in names):
        actions.append(f".venv/bin/python scripts/check_tqqq_live_readiness.py --session-date {session_date} --mode real")
    if any(name.startswith("real_pretrade_checklist") for name in names):
        actions.append(f".venv/bin/python scripts/run_tqqq_real_pretrade_checklist.py --session-date {session_date}")
    if any(name.startswith("real_preflight") for name in names) or any(name.startswith("pre_open_ops_audit") for name in names):
        actions.append(f"export FUTU_ACC_ID=... && bash scripts/run_tqqq_futu_real_preflight.sh {session_date}")
        actions.append(f".venv/bin/python scripts/audit_tqqq_real_daily_ops.py --session-date {session_date} --phase pre_open")
    if any(name.startswith("real_health") for name in names):
        actions.append(
            f"export FUTU_ACC_ID=... NUGGET_TQQQ_REAL_HEALTH_SNAPSHOT=1 && "
            f"bash scripts/run_tqqq_futu_real_health_snapshot.sh {session_date}"
        )
    if "real_daily_lock_clear" in names:
        actions.append("Run scripts/check_tqqq_real_daily_lock.py, inspect metadata, confirm no live REAL runner, then remove stale lock manually if safe.")
    if "real_kill_switch_clear" in names:
        actions.append("Inspect the REAL kill switch reason, then clear only with scripts/check_tqqq_real_kill_switch.py clear --confirm-clear I_ACCEPT_CLEARING_TQQQ_REAL_KILL_SWITCH.")
    if any(name.startswith("daily_index") for name in names) or any(name.startswith("post_run_ops_audit") for name in names):
        actions.append("Run the guarded REAL daily launcher, then inspect daily_run_index and post-run ops audit.")
        actions.append(f".venv/bin/python scripts/archive_tqqq_real_daily_evidence_bundle.py --session-date {session_date}")
    if any(name.startswith("static_file") or name.startswith("manual_mentions") for name in names):
        actions.append("Restore missing scripts/docs/artifacts before considering REAL promotion.")
    if not actions:
        actions.append("No required action from this audit.")
    return actions


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# TQQQ REAL Production Readiness Audit",
        "",
        f"- generated_at_utc: `{audit['generated_at_utc']}`",
        f"- session_date: `{audit['session_date']}`",
        f"- decision: `{audit['decision']}`",
        f"- out_dir: `{audit['out_dir']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in audit["summary"].items():
        lines.append(f"- {key}: `{value}`")
    if audit["blockers"]:
        lines.extend(["", "## Blockers", ""])
        for item in audit["blockers"]:
            lines.append(f"- `{item['name']}`: {item['detail']}")
    if audit["missing_evidence"]:
        lines.extend(["", "## Missing Evidence", ""])
        for item in audit["missing_evidence"]:
            lines.append(f"- `{item['name']}`: {item['detail']}")
    lines.extend(["", "## Next Actions", ""])
    for action in audit["next_actions"]:
        lines.append(f"- {action}")
    lines.extend(["", "## Evidence", ""])
    for key, value in audit["evidence"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Checks", ""])
    for item in audit["checks"]:
        mark = item["status"].upper()
        req = "required" if item["required"] else "optional"
        lines.append(f"- {mark} `{item['name']}` ({req}): {item['detail']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    audit = build_audit(args)
    out_dir = Path(audit["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"production_readiness_{audit['session_date']}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({"audit": str(json_path), "report": str(md_path), "decision": audit["decision"]}, indent=2))
    if audit["decision"] == "READY_FOR_REAL_DAILY":
        return 0
    return 1 if audit["decision"] == "NO_GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
