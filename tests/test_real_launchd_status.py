from __future__ import annotations

import argparse
import plistlib
from pathlib import Path

from scripts.check_tqqq_real_launchd_status import build_status
from scripts.manage_tqqq_real_launchd_agent import build_plist


LABEL = "com.nugget.tqqq.real-daily"


def args_for(
    tmp_path: Path,
    *,
    require_installed: bool = False,
    require_env_file: bool = False,
    require_loaded: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        label=LABEL,
        agent_dir=tmp_path / "agents",
        env_file=tmp_path / "config" / "tqqq_real_launchd.env",
        expected_interval_seconds=300,
        require_installed=require_installed,
        require_env_file=require_env_file,
        require_loaded=require_loaded,
        skip_launchctl=True,
    )


def write_plist(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        plistlib.dump(payload, handle)


def test_launchd_status_passes_when_optional_plist_missing(tmp_path: Path) -> None:
    report = build_status(args_for(tmp_path))

    assert report["passed"] is True
    assert report["decision"] == "NOT_INSTALLED"
    assert report["checks"]["plist_installed"]["pass"] is True


def test_launchd_status_fails_when_required_plist_missing(tmp_path: Path) -> None:
    report = build_status(args_for(tmp_path, require_installed=True))

    assert report["passed"] is False
    assert report["decision"] == "ATTENTION_REQUIRED"
    assert "plist_installed" in report["failed_checks"]


def test_launchd_status_passes_for_valid_plist_and_secure_env(tmp_path: Path) -> None:
    args = args_for(tmp_path, require_installed=True, require_env_file=True)
    plist = build_plist(label=LABEL, env_file=args.env_file, log_dir=tmp_path / "logs", interval_seconds=300)
    write_plist(args.agent_dir / f"{LABEL}.plist", plist)
    args.env_file.parent.mkdir(parents=True)
    args.env_file.write_text("export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1\n", encoding="utf-8")
    args.env_file.chmod(0o600)

    report = build_status(args)

    assert report["passed"] is True
    assert report["decision"] == "INSTALLED_OK"
    assert report["checks"]["no_real_trading_gates_in_plist"]["pass"] is True
    assert report["checks"]["env_file_permissions"]["pass"] is True
    assert report["checks"]["env_real_gates_ready_when_enabled"]["pass"] is True
    assert report["env_gate_summary"]["ready_for_real_launch"] is False
    assert report["env_gate_summary"]["launchd_disabled"]["enabled_for_launch"] is False


def test_launchd_status_reports_enabled_env_with_all_real_gates_ready(tmp_path: Path) -> None:
    args = args_for(tmp_path, require_installed=True, require_env_file=True)
    plist = build_plist(label=LABEL, env_file=args.env_file, log_dir=tmp_path / "logs", interval_seconds=300)
    write_plist(args.agent_dir / f"{LABEL}.plist", plist)
    args.env_file.parent.mkdir(parents=True)
    args.env_file.write_text(
        "\n".join(
            [
                "export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=0",
                "export NUGGET_TQQQ_REAL_DAILY_ENABLED=1",
                "export NUGGET_ALLOW_REAL_TRADING=1",
                "export NUGGET_REAL_TRADING_CONFIRMATION='I_ACCEPT_REAL_TQQQ_TRADING'",
                "export FUTU_ACC_ID=12345678 # redacted in report",
                "export BROKER_MAX_SUBMIT_ORDERS=1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    args.env_file.chmod(0o600)

    report = build_status(args)

    assert report["passed"] is True
    assert report["env_gate_summary"]["ready_for_real_launch"] is True
    assert report["env_gate_summary"]["failed_real_gates"] == []
    assert report["checks"]["env_real_gates_ready_when_enabled"]["detail"] == "ready"


def test_launchd_status_fails_when_enabled_env_has_uncapped_entry_submits(tmp_path: Path) -> None:
    args = args_for(tmp_path, require_installed=True, require_env_file=True)
    plist = build_plist(label=LABEL, env_file=args.env_file, log_dir=tmp_path / "logs", interval_seconds=300)
    write_plist(args.agent_dir / f"{LABEL}.plist", plist)
    args.env_file.parent.mkdir(parents=True)
    args.env_file.write_text(
        "\n".join(
            [
                "export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=0",
                "export NUGGET_TQQQ_REAL_DAILY_ENABLED=1",
                "export NUGGET_ALLOW_REAL_TRADING=1",
                "export NUGGET_REAL_TRADING_CONFIRMATION=I_ACCEPT_REAL_TQQQ_TRADING",
                "export FUTU_ACC_ID=12345678",
                "export BROKER_MAX_SUBMIT_ORDERS=0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    args.env_file.chmod(0o600)

    report = build_status(args)

    assert report["passed"] is False
    assert "env_real_gates_ready_when_enabled" in report["failed_checks"]
    assert report["env_gate_summary"]["ready_for_real_launch"] is False
    assert "BROKER_MAX_SUBMIT_ORDERS" in report["env_gate_summary"]["failed_real_gates"]
    assert report["env_gate_summary"]["real_gates"]["BROKER_MAX_SUBMIT_ORDERS"] == {
        "pass": False,
        "detail": "value=0",
    }


def test_launchd_status_fails_when_enabled_env_is_missing_real_gates(tmp_path: Path) -> None:
    args = args_for(tmp_path, require_installed=True, require_env_file=True)
    plist = build_plist(label=LABEL, env_file=args.env_file, log_dir=tmp_path / "logs", interval_seconds=300)
    write_plist(args.agent_dir / f"{LABEL}.plist", plist)
    args.env_file.parent.mkdir(parents=True)
    args.env_file.write_text("export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=0\n", encoding="utf-8")
    args.env_file.chmod(0o600)

    report = build_status(args)

    assert report["passed"] is False
    assert "env_real_gates_ready_when_enabled" in report["failed_checks"]
    assert set(report["env_gate_summary"]["failed_real_gates"]) == {
        "FUTU_ACC_ID",
        "NUGGET_ALLOW_REAL_TRADING",
        "NUGGET_REAL_TRADING_CONFIRMATION",
        "NUGGET_TQQQ_REAL_DAILY_ENABLED",
    }


def test_launchd_status_fails_when_plist_contains_real_trading_gate(tmp_path: Path) -> None:
    args = args_for(tmp_path, require_installed=True)
    plist = build_plist(label=LABEL, env_file=args.env_file, log_dir=tmp_path / "logs", interval_seconds=300)
    plist["EnvironmentVariables"]["NUGGET_ALLOW_REAL_TRADING"] = "1"
    write_plist(args.agent_dir / f"{LABEL}.plist", plist)

    report = build_status(args)

    assert report["passed"] is False
    assert "no_real_trading_gates_in_plist" in report["failed_checks"]
