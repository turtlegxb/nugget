from __future__ import annotations

import argparse
from pathlib import Path

from scripts.check_tqqq_real_kill_switch import CONFIRM_CLEAR, activate_switch, build_check, clear_switch


def args_for(path: Path, *, reason: str = "manual pause", confirm_clear: str = "") -> argparse.Namespace:
    return argparse.Namespace(
        kill_switch_path=path,
        reason=reason,
        operator="tester",
        confirm_clear=confirm_clear,
    )


def test_real_kill_switch_clear_when_file_missing(tmp_path: Path) -> None:
    report = build_check(tmp_path / "REAL_TRADING_DISABLED.json")

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["active"] is False


def test_real_kill_switch_activate_requires_reason(tmp_path: Path) -> None:
    report = activate_switch(args_for(tmp_path / "REAL_TRADING_DISABLED.json", reason=""))

    assert report["decision"] == "REFUSED"
    assert report["passed"] is False


def test_real_kill_switch_activate_and_check(tmp_path: Path) -> None:
    path = tmp_path / "REAL_TRADING_DISABLED.json"
    activated = activate_switch(args_for(path, reason="broker review"))
    checked = build_check(path)

    assert activated["decision"] == "ACTIVATED"
    assert checked["decision"] == "KILL_SWITCH_ACTIVE"
    assert checked["passed"] is False
    assert checked["payload"]["reason"] == "broker review"


def test_real_kill_switch_clear_requires_confirmation(tmp_path: Path) -> None:
    path = tmp_path / "REAL_TRADING_DISABLED.json"
    activate_switch(args_for(path, reason="pause"))

    refused = clear_switch(args_for(path, confirm_clear=""))
    cleared = clear_switch(args_for(path, confirm_clear=CONFIRM_CLEAR))

    assert refused["decision"] == "REFUSED"
    assert refused["passed"] is False
    assert cleared["decision"] == "CLEARED"
    assert cleared["passed"] is True
    assert path.exists() is False
