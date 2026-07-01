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
DEFAULT_OPS_AUDIT_ROOT = ROOT_DIR / "data/live/tqqq_real_ops_audit"
DEFAULT_EVIDENCE_ROOT = ROOT_DIR / "data/live/tqqq_real_evidence_bundle"
EVIDENCE_BUNDLE_SCHEMA_VERSION = 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only guard against accidental same-date REAL daily reruns.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--daily-out-dir", type=Path)
    parser.add_argument("--ops-audit-root", type=Path, default=DEFAULT_OPS_AUDIT_ROOT)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    parser.add_argument("--allow-rerun", action="store_true")
    args = parser.parse_args()

    report = build_guard(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def build_guard(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    daily_out_dir = resolve(args.daily_out_dir, DEFAULT_DAILY_ROOT / session_date)
    ops_audit_root = resolve(args.ops_audit_root, DEFAULT_OPS_AUDIT_ROOT)
    evidence_root = resolve(args.evidence_root, DEFAULT_EVIDENCE_ROOT)
    paths = {
        "daily_index": daily_out_dir / f"daily_run_index_{session_date}.json",
        "post_run_ops_audit": ops_audit_root / session_date / f"real_ops_audit_post_run_{session_date}.json",
        "evidence_bundle": evidence_root / session_date / f"real_evidence_bundle_{session_date}.json",
    }
    completion_checks = {
        "post_run_ops_audit": report_field(paths["post_run_ops_audit"], "decision") == "GO",
        "evidence_bundle": evidence_bundle_complete(paths["evidence_bundle"]),
    }
    diagnostic_checks = {
        "daily_index": report_field(paths["daily_index"], "status") == "PASS",
    }
    completed_markers = [name for name, value in completion_checks.items() if value]
    diagnostic_markers = [name for name, value in diagnostic_checks.items() if value]
    allow_rerun = bool(args.allow_rerun)
    decision = "CLEAR" if not completed_markers else "RERUN_ALLOWED" if allow_rerun else "COMPLETED_RUN_EXISTS"
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "decision": decision,
        "passed": decision in {"CLEAR", "RERUN_ALLOWED"},
        "allow_rerun": allow_rerun,
        "completed_markers": completed_markers,
        "diagnostic_markers": diagnostic_markers,
        "paths": {key: str(path) for key, path in paths.items()},
        "checks": {
            name: {
                "pass": not value or allow_rerun,
                "detail": f"completed={value} path={paths[name]}",
            }
            for name, value in completion_checks.items()
        }
        | {
            name: {
                "pass": True,
                "detail": f"diagnostic_only={value} path={paths[name]}",
            }
            for name, value in diagnostic_checks.items()
        },
    }


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def report_field(path: Path, field: str) -> Any:
    return read_json(path).get(field)


def evidence_bundle_complete(path: Path) -> bool:
    report = read_json(path)
    summary = report.get("summary", {}) if isinstance(report.get("summary"), dict) else {}
    return (
        report.get("schema_version") == EVIDENCE_BUNDLE_SCHEMA_VERSION
        and report.get("decision") == "COMPLETE"
        and report.get("passed") is True
        and int_or_none(summary.get("missing_evidence")) == 0
        and int_or_none(summary.get("failed_blockers")) == 0
    )


def int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
