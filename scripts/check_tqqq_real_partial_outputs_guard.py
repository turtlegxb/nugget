#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
NY_TZ = ZoneInfo("America/New_York")
DEFAULT_DAILY_ROOT = ROOT_DIR / "data/live/tqqq_futu_real_trade"
DEFAULT_LAUNCH_PREVIEW_ROOT = ROOT_DIR / "data/live/tqqq_real_launch_preview"
DEFAULT_READINESS_ROOT = ROOT_DIR / "data/live/tqqq_readiness"
DEFAULT_PREFLIGHT_ROOT = ROOT_DIR / "data/live/tqqq_real_preflight"
DEFAULT_HEALTH_ROOT = ROOT_DIR / "data/live/tqqq_real_health_snapshot"
DEFAULT_OPS_AUDIT_ROOT = ROOT_DIR / "data/live/tqqq_real_ops_audit"
DEFAULT_PRODUCTION_ROOT = ROOT_DIR / "data/live/tqqq_real_production_readiness"
DEFAULT_STATUS_ROOT = ROOT_DIR / "data/live/tqqq_real_daily_status"
DEFAULT_EVIDENCE_ROOT = ROOT_DIR / "data/live/tqqq_real_evidence_bundle"
DEFAULT_PRETRADE_ROOT = ROOT_DIR / "data/live/tqqq_real_pretrade_checklist"
DEFAULT_LAUNCH_REFUSAL_ROOT = ROOT_DIR / "data/live/tqqq_real_launch_refusal"

PARTIAL_OUTPUT_KEYS = [
    "manifest",
    "run_logs",
    "local_summary",
    "local_state",
    "bars",
    "calc_logs",
    "local_events",
    "signals",
    "local_orders",
    "local_trades",
    "daily_check",
    "daily_index",
    "real_order_blotter_csv",
    "real_order_blotter_json",
    "real_order_blotter_md",
    "real_daily_exit_summary_json",
    "real_daily_exit_summary_md",
    "broker_sync_events",
    "reconciliation_csv",
    "reconciliation_json",
    "broker_summary",
    "broker_plan",
    "broker_orders",
    "broker_positions",
    "broker_accinfo",
    "broker_submit_results",
    "broker_cancel_results",
    "broker_exit_decisions",
    "broker_exit_submit_results",
    "broker_ledger",
    "real_preflight_check",
    "launch_preview_json",
    "launch_preview_md",
    "readiness_json",
    "readiness_md",
    "pretrade_checklist_json",
    "pretrade_checklist_md",
    "pretrade_checklist_bundle_link_json",
    "pretrade_checklist_bundle_link_md",
    "daily_launch_refusal_json",
    "daily_launch_refusal_md",
    "preflight_archive_check_json",
    "preflight_archive_check_md",
    "pre_open_ops_audit_json",
    "pre_open_ops_audit_md",
    "post_run_ops_audit_json",
    "post_run_ops_audit_md",
    "health_check_json",
    "health_check_md",
    "production_readiness_json",
    "production_readiness_md",
    "real_daily_status_json",
    "real_daily_status_md",
    "evidence_bundle_json",
    "evidence_bundle_md",
]

DIAGNOSTIC_ONLY_KEYS = {
    "launch_preview_json",
    "launch_preview_md",
    "readiness_json",
    "readiness_md",
    "pretrade_checklist_json",
    "pretrade_checklist_md",
    "pretrade_checklist_bundle_link_json",
    "pretrade_checklist_bundle_link_md",
    "daily_launch_refusal_json",
    "daily_launch_refusal_md",
    "preflight_archive_check_json",
    "preflight_archive_check_md",
    "pre_open_ops_audit_json",
    "pre_open_ops_audit_md",
    "post_run_ops_audit_json",
    "post_run_ops_audit_md",
    "health_check_json",
    "health_check_md",
    "production_readiness_json",
    "production_readiness_md",
    "real_daily_status_json",
    "real_daily_status_md",
    "evidence_bundle_json",
    "evidence_bundle_md",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only guard against overwriting partial TQQQ REAL daily outputs.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--daily-out-dir", type=Path)
    parser.add_argument("--launch-preview-root", type=Path)
    parser.add_argument("--readiness-root", type=Path)
    parser.add_argument("--pretrade-root", type=Path)
    parser.add_argument("--launch-refusal-root", type=Path)
    parser.add_argument("--preflight-root", type=Path)
    parser.add_argument("--health-root", type=Path)
    parser.add_argument("--ops-audit-root", type=Path)
    parser.add_argument("--production-root", type=Path)
    parser.add_argument("--status-root", type=Path)
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--current-run-log", type=Path)
    parser.add_argument("--allow-partial-rerun", action="store_true")
    args = parser.parse_args()

    report = build_guard(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def resolve_optional(path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else ROOT_DIR / path


def normalized(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def allowed_partial_paths(args: argparse.Namespace) -> set[Path]:
    current_run_log = resolve_optional(getattr(args, "current_run_log", None))
    if current_run_log is None:
        return set()
    if current_run_log.parent.name != "logs" or not current_run_log.name.startswith("real_runner_") or current_run_log.suffix != ".log":
        return set()
    return {normalized(current_run_log)}


def build_guard(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    daily_out_dir = resolve(getattr(args, "daily_out_dir", None), DEFAULT_DAILY_ROOT / session_date)
    paths = partial_output_paths(session_date, daily_out_dir)
    paths.update(external_partial_output_paths(session_date, args))
    allowed_paths = allowed_partial_paths(args)
    all_existing = {
        name: file_info(path, allowed_paths) for name, path in paths.items() if has_partial_output(path, allowed_paths)
    }
    existing = {name: info for name, info in all_existing.items() if name not in DIAGNOSTIC_ONLY_KEYS}
    diagnostic_existing = {name: info for name, info in all_existing.items() if name in DIAGNOSTIC_ONLY_KEYS}
    allow = bool(args.allow_partial_rerun)
    decision = "CLEAR" if not existing else "PARTIAL_RERUN_ALLOWED" if allow else "PARTIAL_OUTPUTS_EXIST"
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "decision": decision,
        "passed": decision in {"CLEAR", "PARTIAL_RERUN_ALLOWED"},
        "allow_partial_rerun": allow,
        "daily_out_dir": str(daily_out_dir),
        "allowed_paths": [str(path) for path in sorted(allowed_paths)],
        "existing_outputs": existing,
        "diagnostic_outputs": diagnostic_existing,
        "paths": {name: str(path) for name, path in paths.items()},
        "checks": {
            name: {
                "pass": name not in existing or allow,
                "detail": str(paths[name]) + (" diagnostic_only=true" if name in diagnostic_existing else ""),
            }
            for name in PARTIAL_OUTPUT_KEYS
        },
    }


def is_allowed(path: Path, allowed_paths: set[Path]) -> bool:
    return normalized(path) in allowed_paths


def has_partial_output(path: Path, allowed_paths: set[Path] | None = None) -> bool:
    allowed_paths = allowed_paths or set()
    if path.is_file():
        return path.stat().st_size > 0 and not is_allowed(path, allowed_paths)
    if path.is_dir():
        return any(child.is_file() and child.stat().st_size > 0 and not is_allowed(child, allowed_paths) for child in path.rglob("*"))
    return False


def partial_output_paths(session_date: str, daily_out_dir: Path) -> dict[str, Path]:
    broker_dir = daily_out_dir / "broker_real"
    return {
        "manifest": daily_out_dir / f"daily_run_manifest_{session_date}.json",
        "run_logs": daily_out_dir / "logs",
        "local_summary": daily_out_dir / f"paper_summary_{session_date}.json",
        "local_state": daily_out_dir / f"paper_state_{session_date}.json",
        "bars": daily_out_dir / f"futu_sub_1m_bars_{session_date}.csv",
        "calc_logs": daily_out_dir / f"calc_logs_{session_date}.jsonl",
        "local_events": daily_out_dir / f"paper_events_{session_date}.jsonl",
        "signals": daily_out_dir / f"live_signal_candidates_{session_date}.csv",
        "local_orders": daily_out_dir / f"paper_orders_{session_date}.csv",
        "local_trades": daily_out_dir / f"paper_trades_{session_date}.csv",
        "daily_check": daily_out_dir / f"daily_futu_real_check_{session_date}.json",
        "daily_index": daily_out_dir / f"daily_run_index_{session_date}.json",
        "real_order_blotter_csv": daily_out_dir / f"real_order_blotter_{session_date}.csv",
        "real_order_blotter_json": daily_out_dir / f"real_order_blotter_{session_date}.json",
        "real_order_blotter_md": daily_out_dir / f"real_order_blotter_{session_date}.md",
        "real_daily_exit_summary_json": daily_out_dir / f"real_daily_exit_summary_{session_date}.json",
        "real_daily_exit_summary_md": daily_out_dir / f"real_daily_exit_summary_{session_date}.md",
        "broker_sync_events": daily_out_dir / f"broker_sync_events_{session_date}.jsonl",
        "reconciliation_csv": daily_out_dir / f"broker_local_reconciliation_{session_date}.csv",
        "reconciliation_json": daily_out_dir / f"broker_local_reconciliation_{session_date}.json",
        "broker_summary": broker_dir / f"futu_real_summary_{session_date}.json",
        "broker_plan": broker_dir / f"futu_real_plan_{session_date}.csv",
        "broker_orders": broker_dir / f"futu_real_broker_orders_{session_date}.csv",
        "broker_positions": broker_dir / f"futu_real_positions_{session_date}.csv",
        "broker_accinfo": broker_dir / f"futu_real_accinfo_{session_date}.csv",
        "broker_submit_results": broker_dir / f"futu_real_submit_results_{session_date}.csv",
        "broker_cancel_results": broker_dir / f"futu_real_cancel_results_{session_date}.csv",
        "broker_exit_decisions": broker_dir / f"futu_real_exit_decisions_{session_date}.csv",
        "broker_exit_submit_results": broker_dir / f"futu_real_exit_submit_results_{session_date}.csv",
        "broker_ledger": broker_dir / "futu_real_local_ledger.csv",
        "real_preflight_check": broker_dir / f"real_preflight_check_{session_date}.json",
    }


def external_partial_output_paths(session_date: str, args: argparse.Namespace) -> dict[str, Path]:
    launch_preview_root = resolve(getattr(args, "launch_preview_root", None), DEFAULT_LAUNCH_PREVIEW_ROOT)
    readiness_root = resolve(getattr(args, "readiness_root", None), DEFAULT_READINESS_ROOT)
    pretrade_root = resolve(getattr(args, "pretrade_root", None), DEFAULT_PRETRADE_ROOT)
    launch_refusal_root = resolve(getattr(args, "launch_refusal_root", None), DEFAULT_LAUNCH_REFUSAL_ROOT)
    preflight_root = resolve(getattr(args, "preflight_root", None), DEFAULT_PREFLIGHT_ROOT)
    health_root = resolve(getattr(args, "health_root", None), DEFAULT_HEALTH_ROOT)
    ops_audit_root = resolve(getattr(args, "ops_audit_root", None), DEFAULT_OPS_AUDIT_ROOT)
    production_root = resolve(getattr(args, "production_root", None), DEFAULT_PRODUCTION_ROOT)
    status_root = resolve(getattr(args, "status_root", None), DEFAULT_STATUS_ROOT)
    evidence_root = resolve(getattr(args, "evidence_root", None), DEFAULT_EVIDENCE_ROOT)

    launch_preview_dir = launch_preview_root / session_date
    readiness_dir = readiness_root / session_date
    pretrade_dir = pretrade_root / session_date
    launch_refusal_dir = launch_refusal_root / session_date
    preflight_dir = preflight_root / session_date
    health_dir = health_root / session_date
    ops_audit_dir = ops_audit_root / session_date
    production_dir = production_root / session_date
    status_dir = status_root / session_date
    evidence_dir = evidence_root / session_date

    return {
        "launch_preview_json": launch_preview_dir / f"real_launch_preview_{session_date}.json",
        "launch_preview_md": launch_preview_dir / f"real_launch_preview_{session_date}.md",
        "readiness_json": readiness_dir / f"readiness_real_{session_date}.json",
        "readiness_md": readiness_dir / f"readiness_real_{session_date}.md",
        "pretrade_checklist_json": pretrade_dir / f"real_pretrade_checklist_{session_date}.json",
        "pretrade_checklist_md": pretrade_dir / f"real_pretrade_checklist_{session_date}.md",
        "pretrade_checklist_bundle_link_json": pretrade_dir / f"real_pretrade_checklist_bundle_link_{session_date}.json",
        "pretrade_checklist_bundle_link_md": pretrade_dir / f"real_pretrade_checklist_bundle_link_{session_date}.md",
        "daily_launch_refusal_json": launch_refusal_dir / f"real_daily_launch_refusal_{session_date}.json",
        "daily_launch_refusal_md": launch_refusal_dir / f"real_daily_launch_refusal_{session_date}.md",
        "preflight_archive_check_json": preflight_dir / f"real_preflight_check_{session_date}.json",
        "preflight_archive_check_md": preflight_dir / f"real_preflight_check_{session_date}.md",
        "pre_open_ops_audit_json": ops_audit_dir / f"real_ops_audit_pre_open_{session_date}.json",
        "pre_open_ops_audit_md": ops_audit_dir / f"real_ops_audit_pre_open_{session_date}.md",
        "post_run_ops_audit_json": ops_audit_dir / f"real_ops_audit_post_run_{session_date}.json",
        "post_run_ops_audit_md": ops_audit_dir / f"real_ops_audit_post_run_{session_date}.md",
        "health_check_json": health_dir / f"futu_real_broker_health_check_{session_date}.json",
        "health_check_md": health_dir / f"futu_real_broker_health_check_{session_date}.md",
        "production_readiness_json": production_dir / f"production_readiness_{session_date}.json",
        "production_readiness_md": production_dir / f"production_readiness_{session_date}.md",
        "real_daily_status_json": status_dir / f"real_daily_status_{session_date}.json",
        "real_daily_status_md": status_dir / f"real_daily_status_{session_date}.md",
        "evidence_bundle_json": evidence_dir / f"real_evidence_bundle_{session_date}.json",
        "evidence_bundle_md": evidence_dir / f"real_evidence_bundle_{session_date}.md",
    }


def file_info(path: Path, allowed_paths: set[Path] | None = None) -> dict[str, Any]:
    allowed_paths = allowed_paths or set()
    if path.is_dir():
        files = [child for child in path.rglob("*") if child.is_file() and not is_allowed(child, allowed_paths)]
        nonempty = [child for child in files if child.stat().st_size > 0]
        return {
            "path": str(path),
            "is_dir": True,
            "file_count": int(len(files)),
            "nonempty_file_count": int(len(nonempty)),
            "size_bytes": int(sum(child.stat().st_size for child in nonempty)),
            "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, UTC).replace(microsecond=0).isoformat(),
        }
    info = {
        "path": str(path),
        "is_dir": False,
        "size_bytes": int(path.stat().st_size),
        "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, UTC).replace(microsecond=0).isoformat(),
    }
    if path.suffix == ".json":
        fields = json_report_fields(read_json(path))
        if fields:
            info["report_fields"] = fields
    return info


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def json_report_fields(payload: dict[str, Any]) -> dict[str, Any]:
    fields = {
        key: payload.get(key)
        for key in [
            "passed",
            "decision",
            "status",
            "mode",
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
    return fields


if __name__ == "__main__":
    raise SystemExit(main())
