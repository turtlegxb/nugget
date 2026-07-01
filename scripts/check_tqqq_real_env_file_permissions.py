#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = ROOT_DIR / "config/tqqq_real_launchd.env"


def main() -> int:
    args = parse_args()
    report = build_report(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check permissions for the TQQQ REAL launchd env file.")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    env_file = resolve(args.env_file)
    checks = build_checks(env_file, allow_missing=bool(args.allow_missing))
    failed = [item for item in checks.values() if not item["pass"]]
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "env_file": str(env_file),
        "passed": not failed,
        "decision": "PASS" if not failed else "FAIL",
        "checks": checks,
        "failed_checks": [name for name, item in checks.items() if not item["pass"]],
    }


def build_checks(env_file: Path, *, allow_missing: bool = False) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    exists = env_file.exists()
    checks["exists"] = check(exists or allow_missing, "missing_allowed" if allow_missing and not exists else str(env_file))
    if not exists:
        return checks
    try:
        lstat = env_file.lstat()
        real_stat = env_file.stat()
    except OSError as exc:
        checks["stat_readable"] = check(False, str(exc))
        return checks
    mode = stat.S_IMODE(real_stat.st_mode)
    current_uid = os.getuid()
    checks["regular_file"] = check(stat.S_ISREG(real_stat.st_mode), f"mode={oct(mode)}")
    checks["not_symlink"] = check(not stat.S_ISLNK(lstat.st_mode), "symlink" if stat.S_ISLNK(lstat.st_mode) else "ok")
    checks["owned_by_current_user"] = check(real_stat.st_uid == current_uid, f"owner={real_stat.st_uid} current={current_uid}")
    checks["not_group_or_world_accessible"] = check((mode & 0o077) == 0, f"mode={oct(mode)} required<=0o600")
    checks["not_empty"] = check(real_stat.st_size > 0, f"size={real_stat.st_size}")
    return checks


def check(pass_: bool, detail: str) -> dict[str, Any]:
    return {"pass": bool(pass_), "detail": detail}


if __name__ == "__main__":
    raise SystemExit(main())
