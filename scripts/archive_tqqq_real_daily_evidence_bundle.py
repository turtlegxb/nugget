#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
NY_TZ = ZoneInfo("America/New_York")
DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_real_evidence_bundle"
DEFAULT_DAILY_ROOT = ROOT_DIR / "data/live/tqqq_futu_real_trade"
DEFAULT_READINESS_ROOT = ROOT_DIR / "data/live/tqqq_readiness"
DEFAULT_PREFLIGHT_ROOT = ROOT_DIR / "data/live/tqqq_real_preflight"
DEFAULT_HEALTH_ROOT = ROOT_DIR / "data/live/tqqq_real_health_snapshot"
DEFAULT_OPS_AUDIT_ROOT = ROOT_DIR / "data/live/tqqq_real_ops_audit"
DEFAULT_PRODUCTION_ROOT = ROOT_DIR / "data/live/tqqq_real_production_readiness"
DEFAULT_STATUS_ROOT = ROOT_DIR / "data/live/tqqq_real_daily_status"
DEFAULT_LAUNCH_PREVIEW_ROOT = ROOT_DIR / "data/live/tqqq_real_launch_preview"
DEFAULT_PRETRADE_ROOT = ROOT_DIR / "data/live/tqqq_real_pretrade_checklist"
DEFAULT_LAUNCH_REFUSAL_ROOT = ROOT_DIR / "data/live/tqqq_real_launch_refusal"
DEFAULT_RERUN_ARCHIVE_ROOT = ROOT_DIR / "data/live/tqqq_real_rerun_archives"
DEFAULT_LAUNCHD_ROOT = ROOT_DIR / "data/live/tqqq_launchd"
DEFAULT_EMERGENCY_ROOT = ROOT_DIR / "data/live/tqqq_real_emergency_stop"
REPORT_SCHEMA_VERSION = 2
MUTATING_ACTIONS = {"place_order", "place_exit_order", "cancel_order", "cancel_stale_entry_timeout"}
ORDER_RECORD_REQUIRED_CSV_COLUMNS = {
    "local_orders": ["exec_order_key", "session_date", "status"],
    "local_trades": ["exec_order_key", "session_date", "exit_time_utc"],
    "broker_plan": ["exec_order_key", "session_date", "remark"],
    "broker_submit_results": [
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
    ],
    "broker_cancel_results": [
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
    ],
    "broker_exit_decisions": ["exec_order_key", "session_date", "action"],
    "broker_exit_submit_results": [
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
    ],
    "broker_ledger": [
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
    ],
    "real_order_blotter_csv": ["exec_order_key"],
    "reconciliation_csv": ["exec_order_key"],
}
ORDER_RECORD_REQUIRED_VALUE_COLUMNS = {
    "broker_submit_results": [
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
    ],
    "broker_cancel_results": [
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
    ],
    "broker_exit_submit_results": [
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
    ],
    "broker_ledger": [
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
    ],
}
READY_CALC_AUDIT_FIELDS = [
    "deployment_artifact",
    "model_bundle",
    "model_bundle_loaded",
    "threshold_source",
    "thresholds",
    "soft_fill_threshold",
    "feature_columns",
]
MANIFEST_REQUIRED_RUNTIME_PATH_FIELDS = [
    "readiness_root",
    "pretrade_root",
    "launch_preview_root",
    "launch_refusal_root",
    "preflight_root",
    "health_root",
    "ops_audit_root",
    "production_root",
    "status_root",
    "evidence_root",
    "rerun_archive_root",
    "launchd_out_root",
    "launchd_rendered_agent_dir",
    "launchd_installed_agent_dir",
    "launchd_env_file",
    "kill_switch_path",
]

REQUIRED_FILE_KEYS = [
    "readiness_report",
    "readiness_report_md",
    "launch_preview",
    "launch_preview_report",
    "pretrade_checklist",
    "pretrade_checklist_report",
    "pretrade_checklist_bundle_link",
    "pretrade_checklist_bundle_link_report",
    "preflight_check",
    "preflight_check_report",
    "pre_open_ops_audit",
    "pre_open_ops_audit_report",
    "manifest",
    "manifest_report",
    "run_log",
    "calc_logs",
    "local_events",
    "local_orders",
    "local_trades",
    "daily_check",
    "daily_check_report",
    "daily_index",
    "daily_index_report",
    "real_order_blotter_csv",
    "real_order_blotter_json",
    "real_order_blotter_report",
    "broker_sync_events",
    "reconciliation_csv",
    "reconciliation_json",
    "reconciliation_report",
    "broker_summary",
    "broker_report",
    "broker_plan",
    "broker_orders",
    "broker_positions",
    "broker_accinfo",
    "broker_submit_results",
    "broker_cancel_results",
    "broker_exit_decisions",
    "broker_exit_submit_results",
    "broker_ledger",
    "health_check",
    "health_check_report",
    "health_summary",
    "health_report",
    "health_orders",
    "health_positions",
    "health_accinfo",
    "post_run_ops_audit",
    "post_run_ops_audit_report",
    "production_readiness",
    "production_readiness_report",
    "operator_status",
    "operator_status_report",
    "exit_summary",
    "exit_summary_report",
]

REPORT_EXPECTATIONS = {
    "readiness_report": ("passed", True),
    "launch_preview": ("decision", "READY_TO_LAUNCH"),
    "pretrade_checklist": ("passed", True),
    "pretrade_checklist_bundle_link": ("hash_matches", True),
    "preflight_check": ("passed", True),
    "pre_open_ops_audit": ("decision", "GO"),
    "daily_check": ("passed", True),
    "daily_index": ("status", "PASS"),
    "health_check": ("passed", True),
    "post_run_ops_audit": ("decision", "GO"),
    "production_readiness": ("decision", "READY_FOR_REAL_DAILY"),
    "operator_status": ("decision", "DAY_COMPLETE"),
    "exit_summary": ("decision", "CLEAN_EXIT"),
    "emergency_stop_check": ("passed", True),
}

REPORT_SCHEMA_EXPECTATIONS = {
    "production_readiness": REPORT_SCHEMA_VERSION,
    "operator_status": REPORT_SCHEMA_VERSION,
}
EXIT_SUMMARY_REQUIRED_ZERO_STATUS_KEYS = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a read-only end-of-day evidence bundle index for one TQQQ REAL daily run."
    )
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--daily-out-dir", type=Path)
    parser.add_argument("--broker-dir", type=Path)
    parser.add_argument("--readiness-report", type=Path)
    parser.add_argument("--launch-preview", type=Path)
    parser.add_argument("--launch-refusal", type=Path)
    parser.add_argument("--pretrade-checklist", type=Path)
    parser.add_argument("--pretrade-checklist-bundle-link", type=Path)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--health-dir", type=Path)
    parser.add_argument("--health-report", type=Path)
    parser.add_argument("--pre-open-audit", type=Path)
    parser.add_argument("--post-run-audit", type=Path)
    parser.add_argument("--daily-index", type=Path)
    parser.add_argument("--production-readiness", type=Path)
    parser.add_argument("--operator-status", type=Path)
    parser.add_argument("--exit-summary", type=Path)
    parser.add_argument("--rerun-archive-root", type=Path, default=DEFAULT_RERUN_ARCHIVE_ROOT)
    parser.add_argument("--launchd-out-root", type=Path, default=DEFAULT_LAUNCHD_ROOT)
    parser.add_argument("--emergency-root", type=Path, default=DEFAULT_EMERGENCY_ROOT)
    parser.add_argument("--emergency-out-dir", type=Path)
    parser.add_argument("--emergency-check", type=Path)
    return parser.parse_args()


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def resolve_optional(path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else ROOT_DIR / path


def build_bundle(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    out_dir = resolve(args.out_dir, Path(args.out_root) / session_date)
    daily_out_dir = resolve(args.daily_out_dir, DEFAULT_DAILY_ROOT / session_date)
    broker_dir = resolve(args.broker_dir, daily_out_dir / "broker_real")
    health_dir = resolve(args.health_dir, DEFAULT_HEALTH_ROOT / session_date)
    rerun_archive_root = resolve(getattr(args, "rerun_archive_root", None), DEFAULT_RERUN_ARCHIVE_ROOT)
    launchd_out_root = resolve(getattr(args, "launchd_out_root", None), DEFAULT_LAUNCHD_ROOT)
    emergency_root = resolve(getattr(args, "emergency_root", None), DEFAULT_EMERGENCY_ROOT)
    emergency_out_dir = resolve_optional(getattr(args, "emergency_out_dir", None))
    if emergency_out_dir is None:
        emergency_out_dir = latest_emergency_stop_dir(emergency_root, session_date)
    emergency_check = resolve_optional(getattr(args, "emergency_check", None))
    if emergency_check is None and emergency_out_dir is not None:
        emergency_check = emergency_out_dir / f"real_emergency_stop_check_{session_date}.json"
    preflight_report = resolve_preflight_report(args.preflight_report, session_date, broker_dir)
    manifest_path = daily_out_dir / f"daily_run_manifest_{session_date}.json"

    paths = evidence_paths(
        session_date=session_date,
        daily_out_dir=daily_out_dir,
        broker_dir=broker_dir,
        health_dir=health_dir,
        readiness_report=resolve(
            args.readiness_report,
            DEFAULT_READINESS_ROOT / session_date / f"readiness_real_{session_date}.json",
        ),
        launch_preview=resolve(
            args.launch_preview,
            DEFAULT_LAUNCH_PREVIEW_ROOT / session_date / f"real_launch_preview_{session_date}.json",
        ),
        pretrade_checklist=resolve(
            getattr(args, "pretrade_checklist", None),
            DEFAULT_PRETRADE_ROOT / session_date / f"real_pretrade_checklist_{session_date}.json",
        ),
        pretrade_checklist_bundle_link=resolve(
            getattr(args, "pretrade_checklist_bundle_link", None),
            DEFAULT_PRETRADE_ROOT / session_date / f"real_pretrade_checklist_bundle_link_{session_date}.json",
        ),
        launch_refusal=resolve(
            getattr(args, "launch_refusal", None),
            DEFAULT_LAUNCH_REFUSAL_ROOT / session_date / f"real_daily_launch_refusal_{session_date}.json",
        ),
        preflight_report=preflight_report,
        pre_open_audit=resolve(
            args.pre_open_audit,
            DEFAULT_OPS_AUDIT_ROOT / session_date / f"real_ops_audit_pre_open_{session_date}.json",
        ),
        post_run_audit=resolve(
            args.post_run_audit,
            DEFAULT_OPS_AUDIT_ROOT / session_date / f"real_ops_audit_post_run_{session_date}.json",
        ),
        daily_index=resolve(args.daily_index, daily_out_dir / f"daily_run_index_{session_date}.json"),
        run_log=manifest_run_log_path(manifest_path) or latest_run_log_path(daily_out_dir, session_date),
        health_report=resolve(args.health_report, health_dir / f"futu_real_broker_health_check_{session_date}.json"),
        production_readiness=resolve(
            args.production_readiness,
            DEFAULT_PRODUCTION_ROOT / session_date / f"production_readiness_{session_date}.json",
        ),
        operator_status=resolve(
            args.operator_status,
            DEFAULT_STATUS_ROOT / session_date / f"real_daily_status_{session_date}.json",
        ),
        exit_summary=resolve(
            getattr(args, "exit_summary", None),
            daily_out_dir / f"real_daily_exit_summary_{session_date}.json",
        ),
        rerun_archive_manifest=latest_rerun_archive_manifest(rerun_archive_root, session_date),
        launchd_tick_events=launchd_out_root / f"real_launchd_tick_events_{session_date}.jsonl",
        launchd_tick_latest=launchd_out_root / f"real_launchd_tick_latest_{session_date}.json",
        emergency_out_dir=emergency_out_dir,
        emergency_check=emergency_check,
    )
    evidence = {
        name: file_evidence(name, path, required=name in REQUIRED_FILE_KEYS, session_date=session_date)
        for name, path in paths.items()
    }
    checks = build_checks(evidence)
    missing = [item for item in checks if item["required"] and item["status"] == "missing"]
    failed = [item for item in checks if item["required"] and item["status"] == "fail"]
    if failed:
        decision = "NO_GO"
    elif missing:
        decision = "NEEDS_EVIDENCE"
    else:
        decision = "COMPLETE"

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "decision": decision,
        "passed": decision == "COMPLETE",
        "out_dir": str(out_dir),
        "daily_out_dir": str(daily_out_dir),
        "broker_dir": str(broker_dir),
        "health_dir": str(health_dir),
        "rerun_archive_root": str(rerun_archive_root),
        "launchd_out_root": str(launchd_out_root),
        "emergency_root": str(emergency_root),
        "emergency_out_dir": str(emergency_out_dir or ""),
        "summary": {
            "evidence_files": int(len(evidence)),
            "required_files": int(sum(1 for item in evidence.values() if item["required"])),
            "required_present": int(
                sum(1 for item in evidence.values() if item["required"] and item["exists"] and item["is_file"])
            ),
            "missing_evidence": int(len(missing)),
            "failed_blockers": int(len(failed)),
        },
        "blockers": summarize_items(failed),
        "missing_evidence": summarize_items(missing),
        "next_actions": next_actions(missing, failed, session_date),
        "evidence": evidence,
        "checks": checks,
    }


def resolve_preflight_report(path: Path | None, session_date: str, broker_dir: Path) -> Path:
    if path is not None:
        return resolve(path, path)
    canonical = DEFAULT_PREFLIGHT_ROOT / session_date / f"real_preflight_check_{session_date}.json"
    broker = broker_dir / f"real_preflight_check_{session_date}.json"
    if not canonical.exists() and broker.exists():
        return broker
    return canonical


def manifest_run_log_path(manifest_path: Path) -> Path | None:
    manifest = read_json(manifest_path)
    inputs = manifest.get("inputs", {}) if isinstance(manifest.get("inputs"), dict) else {}
    run_log = inputs.get("run_log", {}) if isinstance(inputs.get("run_log"), dict) else {}
    path = str(run_log.get("path", ""))
    if not path:
        expected = manifest.get("expected_outputs", {}) if isinstance(manifest.get("expected_outputs"), dict) else {}
        path = str(expected.get("run_log", ""))
    return Path(path) if path else None


def latest_run_log_path(daily_out_dir: Path, session_date: str) -> Path | None:
    logs_dir = daily_out_dir / "logs"
    if not logs_dir.exists():
        return None
    matches = [path for path in logs_dir.glob(f"*runner*{session_date}*.log") if path.is_file()]
    if not matches:
        return None
    return max(matches, key=lambda path: path.stat().st_mtime)


def evidence_paths(
    *,
    session_date: str,
    daily_out_dir: Path,
    broker_dir: Path,
    health_dir: Path,
    readiness_report: Path,
    launch_preview: Path,
    pretrade_checklist: Path,
    pretrade_checklist_bundle_link: Path,
    launch_refusal: Path,
    preflight_report: Path,
    pre_open_audit: Path,
    post_run_audit: Path,
    daily_index: Path,
    run_log: Path | None,
    health_report: Path,
    production_readiness: Path,
    operator_status: Path,
    exit_summary: Path,
    rerun_archive_manifest: Path | None,
    launchd_tick_events: Path,
    launchd_tick_latest: Path,
    emergency_out_dir: Path | None,
    emergency_check: Path | None,
) -> dict[str, Path]:
    paths = {
        "readiness_report": readiness_report,
        "readiness_report_md": readiness_report.with_suffix(".md"),
        "launch_preview": launch_preview,
        "launch_preview_report": launch_preview.with_suffix(".md"),
        "pretrade_checklist": pretrade_checklist,
        "pretrade_checklist_report": pretrade_checklist.with_suffix(".md"),
        "pretrade_checklist_bundle_link": pretrade_checklist_bundle_link,
        "pretrade_checklist_bundle_link_report": pretrade_checklist_bundle_link.with_suffix(".md"),
        "daily_launch_refusal": launch_refusal,
        "daily_launch_refusal_report": launch_refusal.with_suffix(".md"),
        "preflight_check": preflight_report,
        "preflight_check_report": preflight_report.with_suffix(".md"),
        "pre_open_ops_audit": pre_open_audit,
        "pre_open_ops_audit_report": pre_open_audit.with_suffix(".md"),
        "manifest": daily_out_dir / f"daily_run_manifest_{session_date}.json",
        "manifest_report": daily_out_dir / f"daily_run_manifest_{session_date}.md",
        "run_log": run_log or daily_out_dir / "logs" / f"real_runner_{session_date}.log",
        "run_log_dir": daily_out_dir / "logs",
        "local_summary": daily_out_dir / f"paper_summary_{session_date}.json",
        "local_report": daily_out_dir / f"paper_report_{session_date}.md",
        "local_state": daily_out_dir / f"paper_state_{session_date}.json",
        "bars": daily_out_dir / f"futu_sub_1m_bars_{session_date}.csv",
        "calc_logs": daily_out_dir / f"calc_logs_{session_date}.jsonl",
        "local_events": daily_out_dir / f"paper_events_{session_date}.jsonl",
        "signals": daily_out_dir / f"live_signal_candidates_{session_date}.csv",
        "local_orders": daily_out_dir / f"paper_orders_{session_date}.csv",
        "local_trades": daily_out_dir / f"paper_trades_{session_date}.csv",
        "daily_check": daily_out_dir / f"daily_futu_real_check_{session_date}.json",
        "daily_check_report": daily_out_dir / f"daily_futu_real_check_{session_date}.md",
        "daily_index": daily_index,
        "daily_index_report": daily_out_dir / f"daily_run_index_{session_date}.md",
        "real_order_blotter_csv": daily_out_dir / f"real_order_blotter_{session_date}.csv",
        "real_order_blotter_json": daily_out_dir / f"real_order_blotter_{session_date}.json",
        "real_order_blotter_report": daily_out_dir / f"real_order_blotter_{session_date}.md",
        "broker_sync_events": daily_out_dir / f"broker_sync_events_{session_date}.jsonl",
        "reconciliation_csv": daily_out_dir / f"broker_local_reconciliation_{session_date}.csv",
        "reconciliation_json": daily_out_dir / f"broker_local_reconciliation_{session_date}.json",
        "reconciliation_report": daily_out_dir / f"broker_local_reconciliation_{session_date}.md",
        "broker_summary": broker_dir / f"futu_real_summary_{session_date}.json",
        "broker_report": broker_dir / f"futu_real_report_{session_date}.md",
        "broker_plan": broker_dir / f"futu_real_plan_{session_date}.csv",
        "broker_orders": broker_dir / f"futu_real_broker_orders_{session_date}.csv",
        "broker_positions": broker_dir / f"futu_real_positions_{session_date}.csv",
        "broker_accinfo": broker_dir / f"futu_real_accinfo_{session_date}.csv",
        "broker_submit_results": broker_dir / f"futu_real_submit_results_{session_date}.csv",
        "broker_cancel_results": broker_dir / f"futu_real_cancel_results_{session_date}.csv",
        "broker_exit_decisions": broker_dir / f"futu_real_exit_decisions_{session_date}.csv",
        "broker_exit_submit_results": broker_dir / f"futu_real_exit_submit_results_{session_date}.csv",
        "broker_ledger": broker_dir / "futu_real_local_ledger.csv",
        "health_check": health_report,
        "health_check_report": health_dir / f"futu_real_broker_health_check_{session_date}.md",
        "health_summary": health_dir / f"futu_real_summary_{session_date}.json",
        "health_report": health_dir / f"futu_real_report_{session_date}.md",
        "health_orders": health_dir / f"futu_real_broker_orders_{session_date}.csv",
        "health_positions": health_dir / f"futu_real_positions_{session_date}.csv",
        "health_accinfo": health_dir / f"futu_real_accinfo_{session_date}.csv",
        "post_run_ops_audit": post_run_audit,
        "post_run_ops_audit_report": post_run_audit.with_suffix(".md"),
        "production_readiness": production_readiness,
        "production_readiness_report": production_readiness.with_suffix(".md"),
        "operator_status": operator_status,
        "operator_status_report": operator_status.with_suffix(".md"),
        "exit_summary": exit_summary,
        "exit_summary_report": exit_summary.with_suffix(".md"),
        "launchd_tick_events": launchd_tick_events,
        "launchd_tick_latest": launchd_tick_latest,
        "launchd_tick_latest_report": launchd_tick_latest.with_suffix(".md"),
    }
    if rerun_archive_manifest is not None:
        paths["rerun_archive_manifest"] = rerun_archive_manifest
    if emergency_out_dir is not None:
        paths.update(
            {
                "emergency_stop_out_dir": emergency_out_dir,
                "emergency_stop_check": emergency_check
                or emergency_out_dir / f"real_emergency_stop_check_{session_date}.json",
                "emergency_stop_check_report": (
                    emergency_check or emergency_out_dir / f"real_emergency_stop_check_{session_date}.json"
                ).with_suffix(".md"),
                "emergency_stop_run_log": latest_emergency_run_log_path(emergency_out_dir, session_date)
                or emergency_out_dir / "logs" / f"real_emergency_stop_{session_date}.log",
                "emergency_stop_summary": emergency_out_dir / f"futu_real_summary_{session_date}.json",
                "emergency_stop_report": emergency_out_dir / f"futu_real_report_{session_date}.md",
                "emergency_stop_broker_orders": emergency_out_dir / f"futu_real_broker_orders_{session_date}.csv",
                "emergency_stop_positions": emergency_out_dir / f"futu_real_positions_{session_date}.csv",
                "emergency_stop_accinfo": emergency_out_dir / f"futu_real_accinfo_{session_date}.csv",
                "emergency_stop_cancel_results": emergency_out_dir / f"futu_real_cancel_results_{session_date}.csv",
                "emergency_stop_ledger": emergency_out_dir / "futu_real_local_ledger.csv",
            }
        )
    return paths


def latest_emergency_stop_dir(root: Path, session_date: str) -> Path | None:
    session_dir = root / session_date
    if not session_dir.exists():
        return None
    matches = [path for path in session_dir.iterdir() if path.is_dir()]
    if not matches:
        return None
    return max(matches, key=lambda path: (path.stat().st_mtime, str(path)))


def latest_emergency_run_log_path(out_dir: Path, session_date: str) -> Path | None:
    logs_dir = out_dir / "logs"
    if not logs_dir.exists():
        return None
    matches = [path for path in logs_dir.glob(f"real_emergency_stop_{session_date}_*.log") if path.is_file()]
    if not matches:
        matches = [path for path in logs_dir.glob(f"*emergency*{session_date}*.log") if path.is_file()]
    if not matches:
        return None
    return max(matches, key=lambda path: (path.stat().st_mtime, str(path)))


def latest_rerun_archive_manifest(root: Path, session_date: str) -> Path | None:
    session_dir = root / session_date
    if not session_dir.exists():
        return None
    matches = [path for path in session_dir.glob(f"*/rerun_archive_manifest_{session_date}.json") if path.is_file()]
    if not matches:
        return None
    return max(matches, key=lambda path: (path.stat().st_mtime, str(path)))


def file_evidence(name: str, path: Path, *, required: bool, session_date: str = "") -> dict[str, Any]:
    exists = path.exists()
    is_file = exists and path.is_file()
    is_dir = exists and path.is_dir()
    payload = read_json(path) if is_file and path.suffix == ".json" else {}
    item = {
        "name": name,
        "path": str(path),
        "required": bool(required),
        "exists": bool(exists),
        "is_file": bool(is_file),
        "is_dir": bool(is_dir),
        "size_bytes": int(path.stat().st_size) if exists and is_file else 0,
        "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, UTC).replace(microsecond=0).isoformat()
        if exists
        else "",
        "sha256": sha256_file(path) if is_file else "",
        "row_count": row_count(path) if is_file else None,
    }
    if payload:
        item["report_fields"] = report_fields(payload)
        if name == "manifest":
            item["manifest_summary"] = manifest_summary(payload, session_date)
        if name == "exit_summary":
            item["exit_summary_status_summary"] = exit_summary_status_summary(payload)
        if name == "broker_summary":
            item["broker_summary"] = broker_summary_fields(payload)
        if name == "rerun_archive_manifest":
            entries = payload.get("entries", [])
            item["archive_dir"] = str(payload.get("archive_dir", ""))
            item["archive_decision"] = str(payload.get("decision", ""))
            item["archive_entry_count"] = int(len(entries)) if isinstance(entries, list) else 0
    if is_file and path.suffix == ".csv":
        columns = csv_columns(path)
        item["csv_columns"] = columns
        if name in ORDER_RECORD_REQUIRED_CSV_COLUMNS:
            item["csv_missing_required_columns"] = missing_required_csv_columns(
                columns,
                ORDER_RECORD_REQUIRED_CSV_COLUMNS[name],
            )
        if name in ORDER_RECORD_REQUIRED_VALUE_COLUMNS:
            item["csv_missing_required_value_summary"] = missing_required_csv_values(
                path,
                ORDER_RECORD_REQUIRED_VALUE_COLUMNS[name],
                session_date,
            )
    if name == "calc_logs" and is_file:
        item["calc_log_summary"] = calc_log_summary(path, session_date)
    if name == "local_events" and is_file:
        item["local_event_summary"] = local_event_summary(path, session_date)
    if name == "broker_sync_events" and is_file:
        item["broker_sync_summary"] = broker_sync_event_summary(path, session_date)
    if is_dir:
        item["file_count"] = int(sum(1 for child in path.rglob("*") if child.is_file()))
    return item


def build_checks(evidence: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for name in REQUIRED_FILE_KEYS:
        item = evidence.get(name, {})
        exists = bool(item.get("exists")) and bool(item.get("is_file"))
        add_check(checks, f"file_exists:{name}", "pass" if exists else "missing", str(item.get("path", "")))
        if exists:
            add_check(
                checks,
                f"file_hash:{name}",
                "pass" if len(str(item.get("sha256", ""))) == 64 else "fail",
                str(item.get("sha256", "")),
            )
    for name, (field, expected) in REPORT_EXPECTATIONS.items():
        item = evidence.get(name, {})
        if not item.get("exists"):
            continue
        fields = item.get("report_fields", {}) if isinstance(item.get("report_fields"), dict) else {}
        actual = fields.get(field)
        add_check(
            checks,
            f"report_expectation:{name}:{field}",
            "pass" if actual == expected else "fail",
            f"actual={actual} expected={expected}",
        )
    for name, expected in REPORT_SCHEMA_EXPECTATIONS.items():
        item = evidence.get(name, {})
        if not item.get("exists"):
            continue
        fields = item.get("report_fields", {}) if isinstance(item.get("report_fields"), dict) else {}
        actual = fields.get("schema_version")
        add_check(
            checks,
            f"report_schema_version:{name}",
            "pass" if actual == expected else "fail",
            f"actual={actual} expected={expected}",
        )

    exit_summary = evidence.get("exit_summary", {})
    if exit_summary.get("exists"):
        status_summary = (
            exit_summary.get("exit_summary_status_summary", {})
            if isinstance(exit_summary.get("exit_summary_status_summary"), dict)
            else {}
        )
        missing_exit_statuses = status_summary.get("missing_required_status_keys", EXIT_SUMMARY_REQUIRED_ZERO_STATUS_KEYS)
        if not isinstance(missing_exit_statuses, list):
            missing_exit_statuses = EXIT_SUMMARY_REQUIRED_ZERO_STATUS_KEYS
        add_check(
            checks,
            "exit_summary_status_summary_complete",
            "pass" if not missing_exit_statuses else "fail",
            ",".join(str(value) for value in missing_exit_statuses),
        )
        nonzero_exit_statuses = status_summary.get("nonzero_required_status_keys", EXIT_SUMMARY_REQUIRED_ZERO_STATUS_KEYS)
        if not isinstance(nonzero_exit_statuses, list):
            nonzero_exit_statuses = EXIT_SUMMARY_REQUIRED_ZERO_STATUS_KEYS
        add_check(
            checks,
            "exit_summary_required_statuses_zero",
            "pass" if not nonzero_exit_statuses else "fail",
            ",".join(str(value) for value in nonzero_exit_statuses),
        )

    manifest = evidence.get("manifest", {})
    if manifest.get("exists"):
        manifest_fields = (
            manifest.get("manifest_summary", {})
            if isinstance(manifest.get("manifest_summary"), dict)
            else {}
        )
        for name, actual, expected in [
            ("manifest_mode_real", manifest_fields.get("mode"), "real"),
            ("manifest_session_scoped", manifest_fields.get("session_date"), manifest_fields.get("expected_session_date")),
        ]:
            add_check(
                checks,
                name,
                "pass" if actual == expected else "fail",
                f"actual={actual} expected={expected}",
            )
        missing_runtime_paths = manifest_fields.get("missing_runtime_path_fields", MANIFEST_REQUIRED_RUNTIME_PATH_FIELDS)
        if not isinstance(missing_runtime_paths, list):
            missing_runtime_paths = MANIFEST_REQUIRED_RUNTIME_PATH_FIELDS
        add_check(
            checks,
            "manifest_runtime_paths_present",
            "pass" if not missing_runtime_paths else "fail",
            ",".join(str(value) for value in missing_runtime_paths),
        )
        max_sync_failures = manifest_fields.get("max_broker_sync_failures")
        add_check(
            checks,
            "manifest_max_broker_sync_failures_present",
            "pass" if isinstance(max_sync_failures, int) and max_sync_failures >= 0 else "fail",
            f"max_broker_sync_failures={max_sync_failures}",
        )
        broker_max_submit_orders = manifest_fields.get("broker_max_submit_orders")
        add_check(
            checks,
            "manifest_broker_max_submit_orders_positive",
            "pass" if isinstance(broker_max_submit_orders, int) and broker_max_submit_orders > 0 else "fail",
            f"broker_max_submit_orders={broker_max_submit_orders}",
        )

    broker_summary = evidence.get("broker_summary", {})
    if broker_summary.get("exists"):
        broker_fields = (
            broker_summary.get("broker_summary", {})
            if isinstance(broker_summary.get("broker_summary"), dict)
            else {}
        )
        add_check(
            checks,
            "broker_summary_real_env",
            "pass" if broker_fields.get("trd_env") == "REAL" and broker_fields.get("uses_futu_simulate_only") is False else "fail",
            f"trd_env={broker_fields.get('trd_env')} uses_futu_simulate_only={broker_fields.get('uses_futu_simulate_only')}",
        )
        add_check(
            checks,
            "broker_summary_real_mutation_enabled",
            "pass" if broker_fields.get("real_preflight") is False and broker_fields.get("real_mutation_enabled") is True else "fail",
            f"real_preflight={broker_fields.get('real_preflight')} real_mutation_enabled={broker_fields.get('real_mutation_enabled')}",
        )
        max_submit_orders = broker_fields.get("max_submit_orders")
        add_check(
            checks,
            "broker_summary_max_submit_orders_positive",
            "pass" if isinstance(max_submit_orders, int) and max_submit_orders > 0 else "fail",
            f"max_submit_orders={max_submit_orders}",
        )
        add_check(
            checks,
            "broker_summary_single_active_guard_enabled",
            "pass" if broker_fields.get("single_active_guard") is True else "fail",
            f"single_active_guard={broker_fields.get('single_active_guard')}",
        )

    calc_logs = evidence.get("calc_logs", {})
    if calc_logs.get("exists"):
        add_check(
            checks,
            "calc_logs_nonempty",
            "pass" if int(calc_logs.get("row_count") or 0) > 0 else "fail",
            str(calc_logs.get("row_count")),
        )
        calc_summary = (
            calc_logs.get("calc_log_summary", {}) if isinstance(calc_logs.get("calc_log_summary"), dict) else {}
        )
        for name, actual, expected in [
            ("calc_logs_parse_ok", calc_summary.get("parse_error_rows"), 0),
            ("calc_logs_events_session_scoped", calc_summary.get("session_mismatch_rows"), 0),
        ]:
            add_check(
                checks,
                name,
                "pass" if actual == expected else "fail",
                f"actual={actual} expected={expected}",
            )
        ready_rows = int(calc_summary.get("live_signal_engine_ready_rows") or 0)
        add_check(
            checks,
            "calc_logs_live_signal_engine_ready_present",
            "pass" if ready_rows > 0 else "fail",
            f"ready_events={ready_rows}",
        )
        missing_ready_fields = calc_summary.get("latest_ready_missing_fields", [])
        if not isinstance(missing_ready_fields, list):
            missing_ready_fields = READY_CALC_AUDIT_FIELDS
        add_check(
            checks,
            "calc_logs_ready_audit_fields_present",
            "pass" if not missing_ready_fields else "fail",
            ",".join(str(value) for value in missing_ready_fields),
        )
        model_bundle_loaded = calc_summary.get("latest_ready_model_bundle_loaded")
        add_check(
            checks,
            "calc_logs_model_bundle_loaded",
            "pass" if model_bundle_loaded is True else "fail",
            f"model_bundle_loaded={model_bundle_loaded}",
        )
        manifest_fields = (
            evidence.get("manifest", {}).get("manifest_summary", {})
            if isinstance(evidence.get("manifest", {}).get("manifest_summary", {}), dict)
            else {}
        )
        for check_name, calc_key, manifest_key in [
            (
                "calc_logs_ready_deployment_artifact_matches_manifest",
                "latest_ready_deployment_artifact",
                "live_deployment_artifact_path",
            ),
            (
                "calc_logs_ready_model_bundle_matches_manifest",
                "latest_ready_model_bundle",
                "live_model_bundle_path",
            ),
        ]:
            calc_path = str(calc_summary.get(calc_key, "") or "")
            manifest_path = str(manifest_fields.get(manifest_key, "") or "")
            add_check(
                checks,
                check_name,
                "pass" if paths_equivalent(calc_path, manifest_path) else "fail",
                f"calc={calc_path} manifest={manifest_path}",
            )
    pretrade = evidence.get("pretrade_checklist", {})
    if pretrade.get("exists"):
        fields = pretrade.get("report_fields", {}) if isinstance(pretrade.get("report_fields"), dict) else {}
        add_check(
            checks,
            "pretrade_checklist_no_broker_calls",
            "pass" if fields.get("broker_calls_executed") is False else "fail",
            f"broker_calls_executed={fields.get('broker_calls_executed')}",
        )
    local_events = evidence.get("local_events", {})
    if local_events.get("exists"):
        event_summary = (
            local_events.get("local_event_summary", {})
            if isinstance(local_events.get("local_event_summary"), dict)
            else {}
        )
        for name, actual, expected in [
            ("local_events_parse_ok", event_summary.get("parse_error_rows"), 0),
            ("local_events_session_scoped", event_summary.get("session_mismatch_rows"), 0),
        ]:
            add_check(
                checks,
                name,
                "pass" if actual == expected else "fail",
                f"actual={actual} expected={expected}",
            )
        event_rows = int(event_summary.get("parsed_rows") or 0)
        add_check(
            checks,
            "local_events_nonempty",
            "pass" if event_rows > 0 else "fail",
            f"events={event_rows}",
        )
        start_rows = int(event_summary.get("start_rows") or 0)
        add_check(
            checks,
            "local_events_lifecycle_start_present",
            "pass" if start_rows > 0 else "fail",
            f"start_rows={start_rows}",
        )
        terminal_rows = int(event_summary.get("terminal_rows") or 0)
        add_check(
            checks,
            "local_events_lifecycle_terminal_present",
            "pass" if terminal_rows > 0 else "fail",
            f"terminal_rows={terminal_rows}",
        )
    broker_sync = evidence.get("broker_sync_events", {})
    if broker_sync.get("exists"):
        broker_sync_summary = (
            broker_sync.get("broker_sync_summary", {})
            if isinstance(broker_sync.get("broker_sync_summary"), dict)
            else {}
        )
        for name, actual, expected in [
            ("broker_sync_events_parse_ok", broker_sync_summary.get("parse_error_rows"), 0),
            ("broker_sync_events_session_scoped", broker_sync_summary.get("session_mismatch_rows"), 0),
            ("broker_sync_events_no_failures", broker_sync_summary.get("failed_rows"), 0),
        ]:
            add_check(
                checks,
                name,
                "pass" if actual == expected else "fail",
                f"actual={actual} expected={expected}",
            )
        event_rows = int(broker_sync_summary.get("parsed_rows") or 0)
        add_check(
            checks,
            "broker_sync_events_nonempty",
            "pass" if event_rows > 0 else "fail",
            f"events={event_rows}",
        )
        final_ok_rows = int(broker_sync_summary.get("final_ok_rows") or 0)
        add_check(
            checks,
            "broker_sync_events_final_ok_present",
            "pass" if final_ok_rows > 0 else "fail",
            f"final_ok_rows={final_ok_rows}",
        )
    for name in [
        "local_orders",
        "local_trades",
        "broker_plan",
        "real_order_blotter_csv",
        "reconciliation_csv",
        "broker_orders",
        "broker_submit_results",
        "broker_cancel_results",
        "broker_exit_decisions",
        "broker_exit_submit_results",
        "broker_ledger",
        "exit_summary",
        "emergency_stop_cancel_results",
        "emergency_stop_ledger",
    ]:
        item = evidence.get(name, {})
        if item.get("exists"):
            add_check(
                checks,
                f"order_record_hash:{name}",
                "pass" if len(str(item.get("sha256", ""))) == 64 else "fail",
                str(item.get("sha256", "")),
            )
    for name, required_columns in ORDER_RECORD_REQUIRED_CSV_COLUMNS.items():
        item = evidence.get(name, {})
        if item.get("exists"):
            missing_columns = item.get("csv_missing_required_columns", required_columns)
            if not isinstance(missing_columns, list):
                missing_columns = required_columns
            add_check(
                checks,
                f"order_record_csv_schema:{name}",
                "pass" if not missing_columns else "fail",
                "missing=" + ",".join(str(value) for value in missing_columns)
                if missing_columns
                else "present",
            )
    for name, required_columns in ORDER_RECORD_REQUIRED_VALUE_COLUMNS.items():
        item = evidence.get(name, {})
        if item.get("exists"):
            summary = (
                item.get("csv_missing_required_value_summary", {})
                if isinstance(item.get("csv_missing_required_value_summary"), dict)
                else {}
            )
            missing_rows = int(summary.get("rows_with_missing_required_values") or 0)
            add_check(
                checks,
                f"order_record_csv_required_values:{name}",
                "pass" if missing_rows == 0 else "fail",
                (
                    f"rows_with_missing_required_values={missing_rows} "
                    f"samples={summary.get('samples', [])}"
                ),
            )
    real_order_blotter = evidence.get("real_order_blotter_json", {})
    if real_order_blotter.get("exists"):
        fields = (
            real_order_blotter.get("report_fields", {})
            if isinstance(real_order_blotter.get("report_fields"), dict)
            else {}
        )
        for field, expected in [
            ("summary_session_scoping_ok", True),
            ("summary_attribution_ok", True),
            ("summary_mutation_keys_unique", True),
            ("summary_unscoped_mutation_rows", 0),
            ("summary_unattributed_mutation_rows", 0),
        ]:
            actual = fields.get(field)
            add_check(
                checks,
                f"real_order_blotter:{field}",
                "pass" if actual == expected else "fail",
                f"actual={actual} expected={expected}",
            )
        summary_rows = fields.get("summary_rows")
        blotter_csv = evidence.get("real_order_blotter_csv", {})
        if summary_rows is not None and blotter_csv.get("exists"):
            csv_rows_value = int(blotter_csv.get("row_count") or 0)
            add_check(
                checks,
                "real_order_blotter:csv_rows_match_summary",
                "pass" if csv_rows_value == int(summary_rows) else "fail",
                f"csv_rows={csv_rows_value} summary_rows={summary_rows}",
            )
    return checks


def add_check(checks: list[dict[str, Any]], name: str, status: str, detail: str, *, required: bool = True) -> None:
    checks.append({"name": name, "status": status, "detail": detail, "required": bool(required)})


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def report_fields(payload: dict[str, Any]) -> dict[str, Any]:
    fields = {
        key: payload.get(key)
        for key in [
            "passed",
            "decision",
            "status",
            "mode",
            "phase",
            "broker_prefix",
            "session_date",
            "schema_version",
            "broker_calls_executed",
            "hash_matches",
        ]
        if key in payload
    }
    refusal = payload.get("refusal", {}) if isinstance(payload.get("refusal"), dict) else {}
    if refusal:
        fields["refusal_kind"] = refusal.get("kind")
        fields["refusal_reason_code"] = refusal.get("reason_code")
        fields["refusal_broker_calls_executed"] = refusal.get("broker_calls_executed")
    summary = payload.get("summary", {}) if isinstance(payload.get("summary"), dict) else {}
    if "refused_before_broker_call" in summary:
        fields["refused_before_broker_call"] = summary.get("refused_before_broker_call")
    for key in [
        "rows",
        "mutation_rows",
        "unscoped_mutation_rows",
        "unattributed_mutation_rows",
        "session_scoping_ok",
        "attribution_ok",
        "mutation_keys_unique",
    ]:
        if key in summary:
            fields[f"summary_{key}"] = summary.get(key)
    return fields


def row_count(path: Path) -> int | None:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return jsonl_rows(path)
    if suffix == ".csv":
        return csv_rows(path)
    return None


def csv_rows(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            rows = list(reader)
    except Exception:
        return 0
    if not rows:
        return 0
    return max(0, len(rows) - 1)


def csv_columns(path: Path) -> list[str]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
    except Exception:
        return []
    return [str(column).strip() for column in header if str(column).strip()]


def missing_required_csv_columns(columns: list[str], required_columns: list[str]) -> list[str]:
    present = {str(column) for column in columns}
    return [column for column in required_columns if column not in present]


def missing_required_csv_values(path: Path, required_columns: list[str], session_date: str) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
    except Exception as exc:
        return {
            "parse_error": str(exc),
            "mutation_rows_checked": 0,
            "rows_with_missing_required_values": 0,
            "samples": [],
        }

    checked = 0
    bad = 0
    samples: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=2):
        action = str(row.get("action", "") or "")
        if action not in MUTATING_ACTIONS:
            continue
        row_session = str(row.get("session_date", "") or "")
        if row_session not in {"", str(session_date)}:
            continue
        checked += 1
        missing = [column for column in required_columns if is_blank_csv_value(row.get(column))]
        if not missing:
            continue
        bad += 1
        if len(samples) < 5:
            samples.append(
                {
                    "line": index,
                    "action": action,
                    "exec_order_key": str(row.get("exec_order_key", "") or ""),
                    "missing": missing,
                }
            )
    return {
        "parse_error": "",
        "mutation_rows_checked": checked,
        "rows_with_missing_required_values": bad,
        "samples": samples,
    }


def is_blank_csv_value(value: Any) -> bool:
    text = str(value if value is not None else "").strip()
    return text == "" or text.lower() in {"nan", "nat", "none", "null"}


def jsonl_rows(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except Exception:
        return 0


def calc_log_summary(path: Path, session_date: str) -> dict[str, Any]:
    rows, parse_error_rows = read_jsonl_dict_rows(path)
    ready_events = [row for row in rows if row.get("type") == "live_signal_engine_ready"]
    latest_ready = ready_events[-1] if ready_events else {}
    missing_ready_fields = missing_ready_calc_audit_fields(latest_ready) if latest_ready else READY_CALC_AUDIT_FIELDS
    session_mismatch_rows = sum(1 for row in rows if str(row.get("session_date", "")) != str(session_date))
    return {
        "parsed_rows": int(len(rows)),
        "parse_error_rows": int(parse_error_rows),
        "session_mismatch_rows": int(session_mismatch_rows),
        "live_signal_engine_ready_rows": int(len(ready_events)),
        "latest_ready_missing_fields": missing_ready_fields,
        "latest_ready_deployment_artifact": str(latest_ready.get("deployment_artifact", "")) if latest_ready else "",
        "latest_ready_model_bundle": str(latest_ready.get("model_bundle", "")) if latest_ready else "",
        "latest_ready_model_bundle_loaded": bool(latest_ready.get("model_bundle_loaded")) if latest_ready else False,
    }


def manifest_summary(payload: dict[str, Any], session_date: str) -> dict[str, Any]:
    config = payload.get("config", {}) if isinstance(payload.get("config"), dict) else {}
    runtime_paths = payload.get("runtime_paths", {}) if isinstance(payload.get("runtime_paths"), dict) else {}
    inputs = payload.get("inputs", {}) if isinstance(payload.get("inputs"), dict) else {}
    live_deployment_artifact = (
        inputs.get("live_deployment_artifact", {}) if isinstance(inputs.get("live_deployment_artifact"), dict) else {}
    )
    live_model_bundle = inputs.get("live_model_bundle", {}) if isinstance(inputs.get("live_model_bundle"), dict) else {}
    missing_runtime_path_fields = [
        key for key in MANIFEST_REQUIRED_RUNTIME_PATH_FIELDS if not str(runtime_paths.get(key, "")).strip()
    ]
    return {
        "mode": str(payload.get("mode", "")),
        "session_date": str(payload.get("session_date", "")),
        "expected_session_date": str(session_date),
        "max_broker_sync_failures": config.get("max_broker_sync_failures"),
        "broker_max_submit_orders": config.get("broker_max_submit_orders"),
        "live_deployment_artifact_path": str(live_deployment_artifact.get("path", "")),
        "live_model_bundle_path": str(live_model_bundle.get("path", "")),
        "missing_runtime_path_fields": missing_runtime_path_fields,
    }


def broker_summary_fields(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "trd_env": str(payload.get("trd_env", "")).upper(),
        "uses_futu_simulate_only": payload.get("uses_futu_simulate_only"),
        "real_preflight": payload.get("real_preflight"),
        "real_mutation_enabled": payload.get("real_mutation_enabled"),
        "max_submit_orders": int_or_none(payload.get("max_submit_orders", payload.get("broker_max_submit_orders"))),
        "single_active_guard": payload.get("single_active_guard"),
        "plan_rows": int_or_none(payload.get("plan_rows")),
        "plan_eligible_rows": int_or_none(payload.get("plan_eligible_rows")),
        "plan_blocked_by_max_submit_orders": int_or_none(payload.get("plan_blocked_by_max_submit_orders")),
    }


def int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def exit_summary_status_summary(payload: dict[str, Any]) -> dict[str, Any]:
    raw_summary = payload.get("status_summary", {}) if isinstance(payload.get("status_summary"), dict) else {}
    parsed: dict[str, int | None] = {key: int_or_none(raw_summary.get(key)) for key in raw_summary}
    missing_required = [key for key in EXIT_SUMMARY_REQUIRED_ZERO_STATUS_KEYS if key not in raw_summary]
    nonzero_required = [
        key
        for key in EXIT_SUMMARY_REQUIRED_ZERO_STATUS_KEYS
        if key in raw_summary and parsed.get(key) != 0
    ]
    return {
        "required_status_keys": EXIT_SUMMARY_REQUIRED_ZERO_STATUS_KEYS,
        "status_summary": parsed,
        "missing_required_status_keys": missing_required,
        "nonzero_required_status_keys": nonzero_required,
    }


def paths_equivalent(left: str, right: str) -> bool:
    left_text = str(left or "").strip()
    right_text = str(right or "").strip()
    if not left_text or not right_text:
        return False
    if left_text == right_text:
        return True
    return str(resolve_comparable_path(left_text)) == str(resolve_comparable_path(right_text))


def resolve_comparable_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path.resolve(strict=False)


def local_event_summary(path: Path, session_date: str) -> dict[str, Any]:
    rows, parse_error_rows = read_jsonl_dict_rows(path)
    session_mismatch_rows = sum(1 for row in rows if str(row.get("session_date", "")) != str(session_date))
    event_types = [str(row.get("type", "")) for row in rows]
    start_rows = sum(1 for value in event_types if value in {"runner_start", "replay_start"})
    terminal_rows = sum(1 for value in event_types if value in {"runner_stop", "replay_stop"})
    return {
        "parsed_rows": int(len(rows)),
        "parse_error_rows": int(parse_error_rows),
        "session_mismatch_rows": int(session_mismatch_rows),
        "start_rows": int(start_rows),
        "terminal_rows": int(terminal_rows),
    }


def broker_sync_event_summary(path: Path, session_date: str) -> dict[str, Any]:
    rows, parse_error_rows = read_jsonl_dict_rows(path)
    session_mismatch_rows = sum(1 for row in rows if str(row.get("session_date", "")) != str(session_date))
    failed_rows = sum(1 for row in rows if str(row.get("status", "")) == "failed")
    final_rows = [row for row in rows if str(row.get("label", "")) == "final"]
    final_ok_rows = sum(
        1
        for row in final_rows
        if str(row.get("status", "")) == "ok" and str(row.get("exit_status", "")) in {"0", "0.0"}
    )
    return {
        "parsed_rows": int(len(rows)),
        "parse_error_rows": int(parse_error_rows),
        "session_mismatch_rows": int(session_mismatch_rows),
        "failed_rows": int(failed_rows),
        "final_rows": int(len(final_rows)),
        "final_ok_rows": int(final_ok_rows),
    }


def read_jsonl_dict_rows(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    errors = 0
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    errors += 1
                    continue
                if isinstance(value, dict):
                    rows.append(value)
                else:
                    errors += 1
    except OSError:
        return [], 1
    return rows, errors


def missing_ready_calc_audit_fields(row: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for key in READY_CALC_AUDIT_FIELDS:
        if key not in row:
            missing.append(key)
            continue
        value = row.get(key)
        if key in {"deployment_artifact", "model_bundle", "threshold_source"}:
            if not str(value or "").strip():
                missing.append(key)
        elif key == "thresholds":
            if not isinstance(value, dict) or not value:
                missing.append(key)
        elif key == "feature_columns":
            try:
                if int(value) <= 0:
                    missing.append(key)
            except (TypeError, ValueError):
                missing.append(key)
    return missing


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_items(items: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"name": str(item["name"]), "detail": str(item["detail"])} for item in items]


def next_actions(missing: list[dict[str, Any]], failed: list[dict[str, Any]], session_date: str) -> list[str]:
    names = {str(item["name"]) for item in missing + failed}
    actions: list[str] = []
    if any("readiness_report" in name for name in names):
        actions.append(f".venv/bin/python scripts/check_tqqq_live_readiness.py --mode real --session-date {session_date}")
    if any("launch_preview" in name for name in names):
        actions.append(f".venv/bin/python scripts/preview_tqqq_real_daily_launch.py --session-date {session_date}")
    if any("pretrade_checklist" in name for name in names):
        actions.append(f".venv/bin/python scripts/run_tqqq_real_pretrade_checklist.py --session-date {session_date}")
    if any("preflight_check" in name or "pre_open_ops_audit" in name for name in names):
        actions.append(f"export FUTU_ACC_ID=... && bash scripts/run_tqqq_futu_real_preflight.sh {session_date}")
        actions.append(f".venv/bin/python scripts/audit_tqqq_real_daily_ops.py --session-date {session_date} --phase pre_open")
    if any("daily_index" in name or "daily_check" in name or "calc_logs" in name or "broker_" in name for name in names):
        actions.append(f"bash scripts/run_tqqq_daily_futu_real_trade.sh {session_date}")
    if any("health_" in name or "post_run_ops_audit" in name for name in names):
        actions.append(
            f"export FUTU_ACC_ID=... NUGGET_TQQQ_REAL_HEALTH_SNAPSHOT=1 && bash scripts/run_tqqq_futu_real_health_snapshot.sh {session_date}"
        )
        actions.append(f".venv/bin/python scripts/audit_tqqq_real_daily_ops.py --session-date {session_date} --phase post_run")
    if any("production_readiness" in name for name in names):
        actions.append(f".venv/bin/python scripts/audit_tqqq_real_production_readiness.py --session-date {session_date}")
    if any("operator_status" in name for name in names):
        actions.append(f".venv/bin/python scripts/summarize_tqqq_real_daily_status.py --session-date {session_date}")
    if not actions:
        actions.append("No required action from this evidence bundle.")
    return dedupe(actions)


def dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def render_markdown(bundle: dict[str, Any]) -> str:
    lines = [
        "# TQQQ REAL Daily Evidence Bundle",
        "",
        f"- generated_at_utc: `{bundle['generated_at_utc']}`",
        f"- session_date: `{bundle['session_date']}`",
        f"- decision: `{bundle['decision']}`",
        f"- passed: `{bundle['passed']}`",
        f"- daily_out_dir: `{bundle['daily_out_dir']}`",
        f"- broker_dir: `{bundle['broker_dir']}`",
        f"- health_dir: `{bundle['health_dir']}`",
        f"- rerun_archive_root: `{bundle['rerun_archive_root']}`",
        f"- launchd_out_root: `{bundle['launchd_out_root']}`",
        f"- emergency_root: `{bundle['emergency_root']}`",
        f"- emergency_out_dir: `{bundle['emergency_out_dir']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in bundle["summary"].items():
        lines.append(f"- {key}: `{value}`")
    if bundle["blockers"]:
        lines.extend(["", "## Blockers", ""])
        for item in bundle["blockers"]:
            lines.append(f"- `{item['name']}`: {item['detail']}")
    if bundle["missing_evidence"]:
        lines.extend(["", "## Missing Evidence", ""])
        for item in bundle["missing_evidence"]:
            lines.append(f"- `{item['name']}`: {item['detail']}")
    lines.extend(["", "## Next Actions", ""])
    for action in bundle["next_actions"]:
        lines.append(f"- {action}")
    diagnostic_refusals: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for name, item in bundle["evidence"].items():
        fields = item.get("report_fields", {}) if isinstance(item.get("report_fields"), dict) else {}
        if fields.get("refusal_reason_code"):
            diagnostic_refusals.append((name, item, fields))
    if diagnostic_refusals:
        lines.extend(["", "## Diagnostic Refusals", ""])
        for name, item, fields in diagnostic_refusals:
            lines.append(
                f"- `{name}`: kind=`{fields.get('refusal_kind')}` "
                f"reason_code=`{fields.get('refusal_reason_code')}` "
                f"broker_calls_executed=`{fields.get('refusal_broker_calls_executed')}` "
                f"refused_before_broker_call=`{fields.get('refused_before_broker_call')}` "
                f"path=`{item.get('path')}`"
            )
    lines.extend(["", "## Evidence Files", ""])
    for name, item in bundle["evidence"].items():
        req = "required" if item["required"] else "optional"
        rows = "" if item.get("row_count") is None else f" rows=`{item.get('row_count')}`"
        lines.append(
            f"- `{name}` ({req}): exists=`{item['exists']}` size=`{item['size_bytes']}`{rows} "
            f"sha256=`{item['sha256']}` path=`{item['path']}`"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    bundle = build_bundle(args)
    out_dir = Path(bundle["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"real_evidence_bundle_{bundle['session_date']}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(bundle), encoding="utf-8")
    print(json.dumps({"bundle": str(json_path), "report": str(md_path), "decision": bundle["decision"]}, indent=2))
    if bundle["decision"] == "COMPLETE":
        return 0
    if bundle["decision"] == "NEEDS_EVIDENCE":
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
