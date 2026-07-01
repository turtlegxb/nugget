from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts.check_tqqq_real_daily_lock import build_check


SESSION = "2026-06-29"


def args_for(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        session_date=SESSION,
        out_root=tmp_path,
        out_dir=tmp_path / SESSION,
        lock_dir=None,
    )


def write_lock(tmp_path: Path, *, pid: int, session_date: str = SESSION) -> Path:
    lock_dir = tmp_path / SESSION / ".real_daily_run.lock"
    lock_dir.mkdir(parents=True)
    metadata = {
        "pid": pid,
        "started_at_utc": "2026-06-29T13:30:00Z",
        "session_date": session_date,
        "futu_acc_id": "12345",
        "run_log": str(tmp_path / SESSION / "logs" / "real_runner.log"),
    }
    (lock_dir / "metadata.json").write_text(json.dumps(metadata, sort_keys=True) + "\n", encoding="utf-8")
    return lock_dir


def test_real_daily_lock_checker_clear_when_lock_absent(tmp_path: Path) -> None:
    report = build_check(args_for(tmp_path))

    assert report["passed"] is True
    assert report["decision"] == "CLEAR"


def test_real_daily_lock_checker_active_when_pid_alive(tmp_path: Path) -> None:
    write_lock(tmp_path, pid=os.getpid())

    report = build_check(args_for(tmp_path))

    assert report["passed"] is False
    assert report["decision"] == "ACTIVE_LOCK"
    assert report["checks"]["pid_not_alive"]["pass"] is False


def test_real_daily_lock_checker_stale_when_pid_dead(tmp_path: Path) -> None:
    write_lock(tmp_path, pid=999999)

    report = build_check(args_for(tmp_path))

    assert report["passed"] is False
    assert report["decision"] == "STALE_LOCK"
    assert report["checks"]["pid_not_alive"]["pass"] is True


def test_real_daily_lock_checker_invalid_when_metadata_missing(tmp_path: Path) -> None:
    (tmp_path / SESSION / ".real_daily_run.lock").mkdir(parents=True)

    report = build_check(args_for(tmp_path))

    assert report["passed"] is False
    assert report["decision"] == "LOCK_UNREADABLE"
    assert report["checks"]["metadata_exists"]["pass"] is False
