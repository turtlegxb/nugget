from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
NY_TZ = ZoneInfo("America/New_York")
DEFAULT_REAL_ROOT = ROOT_DIR / "data/live/tqqq_futu_real_trade"


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose the guarded TQQQ REAL daily-run lock. Read-only.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_REAL_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--lock-dir", type=Path)
    args = parser.parse_args()

    report = build_check(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def build_check(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    out_dir = resolve(args.out_dir, Path(args.out_root) / session_date)
    lock_dir = resolve(args.lock_dir, out_dir / ".real_daily_run.lock")
    metadata_path = lock_dir / "metadata.json"
    checks: dict[str, dict[str, Any]] = {}

    lock_exists = lock_dir.exists()
    checks["lock_dir_absent_or_directory"] = check_bool(
        not lock_exists or lock_dir.is_dir(),
        f"exists={lock_exists} is_dir={lock_dir.is_dir() if lock_exists else False}",
    )
    if not lock_exists:
        decision = "CLEAR"
        checks["lock_absent"] = check_bool(True, str(lock_dir))
        return report(session_date, out_dir, lock_dir, metadata_path, decision, checks, {})

    checks["metadata_exists"] = check_bool(metadata_path.exists(), str(metadata_path))
    metadata = read_json(metadata_path)
    checks["metadata_parse"] = check_bool(bool(metadata), str(metadata_path))
    if not metadata:
        return report(session_date, out_dir, lock_dir, metadata_path, "LOCK_UNREADABLE", checks, metadata)

    metadata_session = str(metadata.get("session_date", ""))
    checks["metadata_session_date"] = check_bool(
        metadata_session == session_date,
        f"metadata={metadata_session} expected={session_date}",
    )
    pid = to_int(metadata.get("pid", 0))
    checks["metadata_pid_present"] = check_bool(pid > 0, f"pid={pid}")
    run_log = Path(str(metadata.get("run_log", ""))) if metadata.get("run_log") else None
    checks["metadata_run_log_present"] = check_bool(bool(run_log), str(run_log or ""))
    if run_log:
        checks["metadata_run_log_path"] = check_bool(str(run_log).endswith(".log"), str(run_log))

    pid_alive = is_pid_alive(pid) if pid > 0 else False
    checks["pid_not_alive"] = check_bool(not pid_alive, f"pid={pid} alive={pid_alive}")
    if pid_alive:
        decision = "ACTIVE_LOCK"
    elif all(item["pass"] for item in checks.values()):
        decision = "STALE_LOCK"
    else:
        decision = "LOCK_INVALID"
    return report(session_date, out_dir, lock_dir, metadata_path, decision, checks, metadata)


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def to_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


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


def check_bool(value: bool, detail: str) -> dict[str, Any]:
    return {"pass": bool(value), "detail": detail}


def report(
    session_date: str,
    out_dir: Path,
    lock_dir: Path,
    metadata_path: Path,
    decision: str,
    checks: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    passed = decision == "CLEAR"
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "decision": decision,
        "passed": passed,
        "out_dir": str(out_dir),
        "lock_dir": str(lock_dir),
        "metadata_path": str(metadata_path),
        "metadata": metadata,
        "checks": checks,
    }


if __name__ == "__main__":
    raise SystemExit(main())
