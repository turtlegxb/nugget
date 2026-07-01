from __future__ import annotations

import argparse
import plistlib
from pathlib import Path

from scripts.manage_tqqq_real_launchd_agent import (
    CONFIRM_INSTALL,
    ROOT_DIR,
    build_plist,
    render_or_install,
    run_action,
)


def test_launchd_plist_uses_tick_wrapper_without_real_trading_gates(tmp_path: Path) -> None:
    env_file = tmp_path / "config" / "tqqq_real_launchd.env"
    log_dir = tmp_path / "logs"

    plist = build_plist(
        label="com.nugget.tqqq.real-daily",
        env_file=env_file,
        log_dir=log_dir,
        interval_seconds=300,
    )

    assert plist["ProgramArguments"] == ["/bin/bash", str(ROOT_DIR / "scripts/run_tqqq_real_launchd_tick.sh")]
    assert plist["WorkingDirectory"] == str(ROOT_DIR)
    assert plist["StartInterval"] == 300
    env = plist["EnvironmentVariables"]
    assert env["NUGGET_TQQQ_REAL_ENV_FILE"] == str(env_file)
    assert "NUGGET_ALLOW_REAL_TRADING" not in env
    assert "NUGGET_REAL_TRADING_CONFIRMATION" not in env
    assert "FUTU_ACC_ID" not in env


def test_launchd_render_writes_disabled_env_template_and_valid_plist(tmp_path: Path) -> None:
    args = argparse.Namespace(
        action="render",
        label="com.nugget.tqqq.real-daily",
        out_dir=tmp_path / "launchd",
        agent_dir=tmp_path / "agents",
        env_file=tmp_path / "config" / "tqqq_real_launchd.env",
        interval_seconds=300,
        load=False,
        confirm_install="",
    )

    report = render_or_install(args, install=False)

    assert report["passed"] is True
    assert report["decision"] == "RENDERED"
    assert report["safety"]["real_trading_gates_in_plist"] is False
    env_text = Path(report["env_example"]).read_text(encoding="utf-8")
    assert "export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1" in env_text
    assert "# export NUGGET_ALLOW_REAL_TRADING=1" in env_text
    assert "export NUGGET_TQQQ_REAL_AUTO_EARLY_CLOSE_DURATION=1" in env_text
    assert "export NUGGET_TQQQ_REAL_KILL_SWITCH_PATH=" in env_text
    assert "export NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE=" in env_text
    assert "export NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT=" in env_text
    assert f"export NUGGET_TQQQ_REAL_LAUNCHD_RENDERED_AGENT_DIR={args.out_dir}" in env_text
    assert f"export NUGGET_TQQQ_REAL_LAUNCHD_AGENT_DIR={args.agent_dir}" in env_text
    assert "export NUGGET_TQQQ_READINESS_ROOT=" in env_text
    assert "export NUGGET_TQQQ_REAL_PRETRADE_ROOT=" in env_text
    assert "export NUGGET_TQQQ_REAL_LAUNCH_PREVIEW_ROOT=" in env_text
    assert "export NUGGET_TQQQ_REAL_PRODUCTION_ROOT=" in env_text
    assert "export NUGGET_TQQQ_REAL_STATUS_ROOT=" in env_text
    assert "export NUGGET_TQQQ_REAL_EVIDENCE_ROOT=" in env_text
    with Path(report["plist_path"]).open("rb") as handle:
        plist = plistlib.load(handle)
    assert plist["Label"] == "com.nugget.tqqq.real-daily"


def test_launchd_install_refuses_without_confirmation(tmp_path: Path) -> None:
    args = argparse.Namespace(
        action="install",
        label="com.nugget.tqqq.real-daily",
        out_dir=tmp_path / "launchd",
        agent_dir=tmp_path / "agents",
        env_file=tmp_path / "config" / "tqqq_real_launchd.env",
        interval_seconds=300,
        load=False,
        confirm_install="",
    )

    report = run_action(args)

    assert report["passed"] is False
    assert report["decision"] == "REFUSED"
    assert CONFIRM_INSTALL in report["reason"]


def test_launchd_bootstrap_env_writes_disabled_secure_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / "config" / "tqqq_real_launchd.env"
    args = argparse.Namespace(
        action="bootstrap-env",
        label="com.nugget.tqqq.real-daily",
        out_dir=tmp_path / "launchd",
        agent_dir=tmp_path / "agents",
        env_file=env_file,
        interval_seconds=300,
        load=False,
        confirm_install="",
        overwrite_env=False,
    )

    report = run_action(args)

    assert report["passed"] is True
    assert report["decision"] == "BOOTSTRAPPED_ENV"
    text = env_file.read_text(encoding="utf-8")
    assert "export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1" in text
    assert "# export NUGGET_ALLOW_REAL_TRADING=1" in text
    assert "# export FUTU_ACC_ID=12345678" in text
    assert "export NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT=" in text
    assert f"export NUGGET_TQQQ_REAL_LAUNCHD_RENDERED_AGENT_DIR={args.out_dir}" in text
    assert f"export NUGGET_TQQQ_REAL_LAUNCHD_AGENT_DIR={args.agent_dir}" in text
    assert "export NUGGET_TQQQ_REAL_PRETRADE_ROOT=" in text
    assert env_file.stat().st_mode & 0o777 == 0o600


def test_launchd_bootstrap_env_refuses_to_overwrite_existing_file(tmp_path: Path) -> None:
    env_file = tmp_path / "config" / "tqqq_real_launchd.env"
    env_file.parent.mkdir(parents=True)
    env_file.write_text("export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1\n# custom note\n", encoding="utf-8")
    args = argparse.Namespace(
        action="bootstrap-env",
        label="com.nugget.tqqq.real-daily",
        out_dir=tmp_path / "launchd",
        agent_dir=tmp_path / "agents",
        env_file=env_file,
        interval_seconds=300,
        load=False,
        confirm_install="",
        overwrite_env=False,
    )

    report = run_action(args)

    assert report["passed"] is False
    assert report["decision"] == "REFUSED"
    assert "custom note" in env_file.read_text(encoding="utf-8")
