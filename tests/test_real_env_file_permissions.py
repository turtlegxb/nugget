from __future__ import annotations

import argparse
import os
from pathlib import Path

from scripts.check_tqqq_real_env_file_permissions import build_report


def args_for(path: Path, *, allow_missing: bool = False) -> argparse.Namespace:
    return argparse.Namespace(env_file=path, allow_missing=allow_missing)


def test_real_env_file_permissions_pass_for_owner_only_file(tmp_path: Path) -> None:
    env_file = tmp_path / "tqqq_real_launchd.env"
    env_file.write_text("export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1\n", encoding="utf-8")
    os.chmod(env_file, 0o600)

    report = build_report(args_for(env_file))

    assert report["passed"] is True
    assert report["checks"]["not_group_or_world_accessible"]["pass"] is True
    assert report["checks"]["not_symlink"]["pass"] is True


def test_real_env_file_permissions_fail_for_group_readable_file(tmp_path: Path) -> None:
    env_file = tmp_path / "tqqq_real_launchd.env"
    env_file.write_text("export FUTU_ACC_ID=123\n", encoding="utf-8")
    os.chmod(env_file, 0o640)

    report = build_report(args_for(env_file))

    assert report["passed"] is False
    assert "not_group_or_world_accessible" in report["failed_checks"]
    assert report["checks"]["not_group_or_world_accessible"]["detail"] == "mode=0o640 required<=0o600"


def test_real_env_file_permissions_fail_for_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.env"
    target.write_text("export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1\n", encoding="utf-8")
    os.chmod(target, 0o600)
    link = tmp_path / "tqqq_real_launchd.env"
    link.symlink_to(target)

    report = build_report(args_for(link))

    assert report["passed"] is False
    assert "not_symlink" in report["failed_checks"]


def test_real_env_file_permissions_allow_missing_when_requested(tmp_path: Path) -> None:
    report = build_report(args_for(tmp_path / "missing.env", allow_missing=True))

    assert report["passed"] is True
    assert report["checks"]["exists"]["detail"] == "missing_allowed"
