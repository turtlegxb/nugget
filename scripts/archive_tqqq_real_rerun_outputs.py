#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.check_tqqq_real_completed_run_guard import build_guard as build_completed_run_guard
from scripts.check_tqqq_real_partial_outputs_guard import (
    DEFAULT_DAILY_ROOT,
    DEFAULT_EVIDENCE_ROOT,
    DEFAULT_HEALTH_ROOT,
    DEFAULT_LAUNCH_REFUSAL_ROOT,
    DEFAULT_LAUNCH_PREVIEW_ROOT,
    DEFAULT_OPS_AUDIT_ROOT,
    DEFAULT_PRETRADE_ROOT,
    DEFAULT_PREFLIGHT_ROOT,
    DEFAULT_PRODUCTION_ROOT,
    DEFAULT_READINESS_ROOT,
    DEFAULT_STATUS_ROOT,
    external_partial_output_paths,
    has_partial_output,
    partial_output_paths,
)


NY_TZ = ZoneInfo("America/New_York")
DEFAULT_ARCHIVE_ROOT = ROOT_DIR / "data/live/tqqq_real_rerun_archives"


def main() -> int:
    parser = argparse.ArgumentParser(description="Archive same-date TQQQ REAL outputs before a supervised rerun.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--daily-out-dir", type=Path)
    parser.add_argument("--launch-preview-root", type=Path, default=DEFAULT_LAUNCH_PREVIEW_ROOT)
    parser.add_argument("--readiness-root", type=Path, default=DEFAULT_READINESS_ROOT)
    parser.add_argument("--pretrade-root", type=Path, default=DEFAULT_PRETRADE_ROOT)
    parser.add_argument("--launch-refusal-root", type=Path, default=DEFAULT_LAUNCH_REFUSAL_ROOT)
    parser.add_argument("--preflight-root", type=Path, default=DEFAULT_PREFLIGHT_ROOT)
    parser.add_argument("--health-root", type=Path, default=DEFAULT_HEALTH_ROOT)
    parser.add_argument("--ops-audit-root", type=Path, default=DEFAULT_OPS_AUDIT_ROOT)
    parser.add_argument("--production-root", type=Path, default=DEFAULT_PRODUCTION_ROOT)
    parser.add_argument("--status-root", type=Path, default=DEFAULT_STATUS_ROOT)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--archive-id")
    parser.add_argument("--reason", default="supervised_rerun")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    report = build_archive(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def build_archive(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    generated_at = datetime.now(UTC).replace(microsecond=0)
    daily_out_dir = resolve(getattr(args, "daily_out_dir", None), DEFAULT_DAILY_ROOT / session_date)
    archive_root = resolve(getattr(args, "archive_root", None), DEFAULT_ARCHIVE_ROOT)
    paths = partial_output_paths(session_date, daily_out_dir)
    paths.update(external_partial_output_paths(session_date, args))
    existing_paths = {key: path for key, path in paths.items() if has_partial_output(path)}
    completed_guard = build_completed_run_guard(
        argparse.Namespace(
            session_date=session_date,
            daily_out_dir=daily_out_dir,
            ops_audit_root=resolve(getattr(args, "ops_audit_root", None), DEFAULT_OPS_AUDIT_ROOT),
            evidence_root=resolve(getattr(args, "evidence_root", None), DEFAULT_EVIDENCE_ROOT),
            allow_rerun=False,
        )
    )
    completed_markers = list(completed_guard.get("completed_markers", []))
    archive_needed = bool(existing_paths or completed_markers)
    archive_id = str(args.archive_id or f"rerun_archive_{generated_at.strftime('%Y%m%dT%H%M%SZ')}")
    archive_dir = unique_archive_dir(archive_root / session_date / archive_id)
    dry_run = bool(getattr(args, "dry_run", False))

    entries: list[dict[str, Any]] = []
    if archive_needed and not dry_run:
        (archive_dir / "files").mkdir(parents=True, exist_ok=False)
        for key in sorted(existing_paths):
            entries.append(copy_existing_output(key, existing_paths[key], archive_dir / "files" / key))

    decision = "NO_ARCHIVE_NEEDED"
    if archive_needed:
        decision = "ARCHIVE_PREVIEW" if dry_run else "ARCHIVED_EXISTING_OUTPUTS"

    report = {
        "generated_at_utc": generated_at.isoformat(),
        "session_date": session_date,
        "decision": decision,
        "passed": True,
        "dry_run": dry_run,
        "reason": str(args.reason),
        "daily_out_dir": str(daily_out_dir),
        "archive_root": str(archive_root),
        "archive_dir": str(archive_dir) if archive_needed else None,
        "completed_markers": completed_markers,
        "existing_output_keys": sorted(existing_paths),
        "entries": entries if not dry_run else preview_entries(existing_paths),
        "completed_run_guard": completed_guard,
    }
    if archive_needed and not dry_run:
        manifest_path = archive_dir / f"rerun_archive_manifest_{session_date}.json"
        report["manifest_path"] = str(manifest_path)
        manifest_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def unique_archive_dir(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.name}_{index:03d}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"unable to allocate unique archive dir under {path.parent}")


def preview_entries(paths: dict[str, Path]) -> list[dict[str, Any]]:
    return [
        {
            "source_key": key,
            "source_path": str(path),
            "source_type": "dir" if path.is_dir() else "file",
            "archived_path": None,
        }
        for key, path in sorted(paths.items())
    ]


def copy_existing_output(key: str, source: Path, dest: Path) -> dict[str, Any]:
    if source.is_file():
        dest.mkdir(parents=True, exist_ok=False)
        archived_file = dest / source.name
        shutil.copy2(source, archived_file)
        return file_entry(key, source, archived_file)
    if source.is_dir():
        dest.mkdir(parents=True, exist_ok=False)
        child_entries = []
        for child in sorted(source.rglob("*")):
            if not child.is_file() or child.stat().st_size <= 0:
                continue
            archived_child = dest / child.relative_to(source)
            archived_child.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(child, archived_child)
            child_entries.append(file_entry(key, child, archived_child))
        return {
            "source_key": key,
            "source_path": str(source),
            "source_type": "dir",
            "archived_path": str(dest),
            "file_count": len(child_entries),
            "size_bytes": int(sum(item["size_bytes"] for item in child_entries)),
            "files": child_entries,
        }
    raise FileNotFoundError(source)


def file_entry(key: str, source: Path, archived: Path) -> dict[str, Any]:
    stat = source.stat()
    return {
        "source_key": key,
        "source_path": str(source),
        "source_type": "file",
        "archived_path": str(archived),
        "size_bytes": int(stat.st_size),
        "source_sha256": sha256_file(source),
        "archived_sha256": sha256_file(archived),
        "source_mtime_utc": datetime.fromtimestamp(stat.st_mtime, UTC).replace(microsecond=0).isoformat(),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
