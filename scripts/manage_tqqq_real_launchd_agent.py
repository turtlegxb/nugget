#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import plistlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LABEL = "com.nugget.tqqq.real-daily"
DEFAULT_OUT_DIR = ROOT_DIR / "data/live/tqqq_launchd"
DEFAULT_AGENT_DIR = Path.home() / "Library/LaunchAgents"
DEFAULT_ENV_FILE = ROOT_DIR / "config/tqqq_real_launchd.env"
CONFIRM_INSTALL = "I_ACCEPT_TQQQ_REAL_LAUNCHD_INSTALL"


def main() -> int:
    args = parse_args()
    report = run_action(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed", False) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render or manage the macOS launchd agent for TQQQ REAL daily runs.")
    parser.add_argument("action", choices=("render", "bootstrap-env", "install", "uninstall", "status"))
    parser.add_argument("--label", default=DEFAULT_LABEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--agent-dir", type=Path, default=DEFAULT_AGENT_DIR)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--load", action="store_true", help="For install/uninstall, also call launchctl.")
    parser.add_argument("--confirm-install", default="")
    parser.add_argument("--overwrite-env", action="store_true", help="For bootstrap-env, replace an existing env file.")
    return parser.parse_args()


def run_action(args: argparse.Namespace) -> dict[str, Any]:
    if args.action == "status":
        return status_agent(args)
    if args.action == "uninstall":
        return uninstall_agent(args)
    if args.action == "bootstrap-env":
        return bootstrap_env_file(args)
    if args.action == "install" and args.confirm_install != CONFIRM_INSTALL:
        return {
            "generated_at_utc": now(),
            "action": args.action,
            "passed": False,
            "decision": "REFUSED",
            "reason": f"set --confirm-install {CONFIRM_INSTALL}",
        }
    return render_or_install(args, install=args.action == "install")


def render_or_install(args: argparse.Namespace, *, install: bool) -> dict[str, Any]:
    label = str(args.label)
    out_dir = resolve(args.out_dir)
    agent_dir = resolve(args.agent_dir)
    env_file = resolve(args.env_file)
    log_dir = out_dir / "logs"
    plist = build_plist(label=label, env_file=env_file, log_dir=log_dir, interval_seconds=int(args.interval_seconds))
    target_dir = agent_dir if install else out_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    plist_path = target_dir / f"{label}.plist"
    write_plist(plist_path, plist)
    env_example_path = write_env_example(
        out_dir / "tqqq_real_launchd.env.example",
        env_file,
        rendered_agent_dir=out_dir,
        installed_agent_dir=agent_dir,
    )
    launchctl_report = maybe_launchctl("bootstrap", label, plist_path) if install and args.load else {}
    return {
        "generated_at_utc": now(),
        "action": "install" if install else "render",
        "passed": not launchctl_report or launchctl_report.get("passed", False),
        "decision": "INSTALLED" if install else "RENDERED",
        "label": label,
        "plist_path": str(plist_path),
        "env_file": str(env_file),
        "env_example": str(env_example_path),
        "load_requested": bool(args.load),
        "launchctl": launchctl_report,
        "safety": {
            "real_trading_gates_in_plist": False,
            "env_file_required_by_tick": True,
            "default_env_template_disabled": True,
            "ny_time_window_checked_by_tick": True,
        },
    }


def build_plist(*, label: str, env_file: Path, log_dir: Path, interval_seconds: int = 300) -> dict[str, Any]:
    if interval_seconds < 60:
        raise ValueError("interval_seconds must be >= 60")
    tick_script = ROOT_DIR / "scripts/run_tqqq_real_launchd_tick.sh"
    return {
        "Label": label,
        "ProgramArguments": ["/bin/bash", str(tick_script)],
        "WorkingDirectory": str(ROOT_DIR),
        "StartInterval": int(interval_seconds),
        "RunAtLoad": False,
        "ProcessType": "Background",
        "EnvironmentVariables": {
            "NUGGET_TQQQ_REAL_ENV_FILE": str(env_file),
            "NUGGET_TQQQ_REAL_LAUNCHD_LABEL": label,
        },
        "StandardOutPath": str(log_dir / f"{label}.out.log"),
        "StandardErrorPath": str(log_dir / f"{label}.err.log"),
    }


def write_plist(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        plistlib.dump(payload, handle, sort_keys=True)


def write_env_example(
    path: Path,
    env_file: Path,
    *,
    rendered_agent_dir: Path | None = None,
    installed_agent_dir: Path | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        env_template_text(
            env_file,
            rendered_agent_dir=rendered_agent_dir,
            installed_agent_dir=installed_agent_dir,
        ),
        encoding="utf-8",
    )
    return path


def env_template_text(
    env_file: Path,
    *,
    rendered_agent_dir: Path | None = None,
    installed_agent_dir: Path | None = None,
) -> str:
    rendered_agent_dir = rendered_agent_dir or DEFAULT_OUT_DIR
    installed_agent_dir = installed_agent_dir or DEFAULT_AGENT_DIR
    return f"""# Copy this file to:
#   {env_file}
#
# Keep disabled until the exact REAL account, OpenD, and runbook checks are ready.
export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1

# Required REAL gates. Do not set these until you intentionally want the daily REAL launcher to run.
# export NUGGET_TQQQ_REAL_DAILY_ENABLED=1
# export NUGGET_ALLOW_REAL_TRADING=1
# export NUGGET_REAL_TRADING_CONFIRMATION=I_ACCEPT_REAL_TQQQ_TRADING
# export FUTU_ACC_ID=12345678

# Optional launch window in America/New_York time. The tick wrapper handles local timezone and DST.
export NUGGET_TQQQ_REAL_LAUNCH_NY_START_HM=0920
export NUGGET_TQQQ_REAL_LAUNCH_NY_END_HM=0935
export NUGGET_TQQQ_REAL_AUTO_EARLY_CLOSE_DURATION=1
export NUGGET_TQQQ_REAL_KILL_SWITCH_PATH={ROOT_DIR}/data/live/tqqq_real_kill_switch/REAL_TRADING_DISABLED.json
export NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE={ROOT_DIR}/config/tqqq_us_market_calendar_overrides.json
export NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT={ROOT_DIR}/data/live/tqqq_launchd
export NUGGET_TQQQ_REAL_LAUNCHD_RENDERED_AGENT_DIR={rendered_agent_dir}
export NUGGET_TQQQ_REAL_LAUNCHD_AGENT_DIR={installed_agent_dir}
export NUGGET_TQQQ_READINESS_ROOT={ROOT_DIR}/data/live/tqqq_readiness
export NUGGET_TQQQ_REAL_PRETRADE_ROOT={ROOT_DIR}/data/live/tqqq_real_pretrade_checklist
export NUGGET_TQQQ_REAL_LAUNCH_PREVIEW_ROOT={ROOT_DIR}/data/live/tqqq_real_launch_preview
export NUGGET_TQQQ_REAL_PRODUCTION_ROOT={ROOT_DIR}/data/live/tqqq_real_production_readiness
export NUGGET_TQQQ_REAL_STATUS_ROOT={ROOT_DIR}/data/live/tqqq_real_daily_status
export NUGGET_TQQQ_REAL_EVIDENCE_ROOT={ROOT_DIR}/data/live/tqqq_real_evidence_bundle

# Optional daily runner parameters.
export QUOTE_SESSION=ALL
export BOOTSTRAP_BARS=240
export DURATION_SECONDS=25200
export MAX_ORDERS=0
export BROKER_POLL_SECONDS=15
export BROKER_ORDER_SESSION=RTH
export BROKER_MAX_SUBMIT_ORDERS=1
export MAX_BROKER_SYNC_FAILURES=3
"""


def bootstrap_env_file(args: argparse.Namespace) -> dict[str, Any]:
    env_file = resolve(args.env_file)
    if env_file.exists() and not bool(getattr(args, "overwrite_env", False)):
        return {
            "generated_at_utc": now(),
            "action": "bootstrap-env",
            "passed": False,
            "decision": "REFUSED",
            "env_file": str(env_file),
            "reason": "env file already exists; rerun with --overwrite-env only after reviewing the existing file",
            "safety": {
                "default_disabled": True,
                "real_gates_enabled": False,
                "chmod": "0600",
            },
        }
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text(
        env_template_text(
            env_file,
            rendered_agent_dir=resolve(args.out_dir),
            installed_agent_dir=resolve(args.agent_dir),
        ),
        encoding="utf-8",
    )
    env_file.chmod(0o600)
    return {
        "generated_at_utc": now(),
        "action": "bootstrap-env",
        "passed": True,
        "decision": "BOOTSTRAPPED_ENV",
        "env_file": str(env_file),
        "overwrote_existing": bool(getattr(args, "overwrite_env", False)),
        "safety": {
            "default_disabled": True,
            "real_gates_enabled": False,
            "chmod": "0600",
        },
        "next_actions": [
            "Edit FUTU_ACC_ID and REAL gates only when you intentionally want launchd to start REAL daily runs.",
            "Run scripts/check_tqqq_real_launchd_status.py --require-env-file before installing or enabling launchd.",
        ],
    }


def uninstall_agent(args: argparse.Namespace) -> dict[str, Any]:
    label = str(args.label)
    plist_path = resolve(args.agent_dir) / f"{label}.plist"
    launchctl_report = maybe_launchctl("bootout", label, plist_path) if args.load else {}
    existed = plist_path.exists()
    if existed:
        plist_path.unlink()
    return {
        "generated_at_utc": now(),
        "action": "uninstall",
        "passed": not launchctl_report or launchctl_report.get("passed", False),
        "decision": "UNINSTALLED",
        "label": label,
        "plist_path": str(plist_path),
        "removed": existed,
        "load_requested": bool(args.load),
        "launchctl": launchctl_report,
    }


def status_agent(args: argparse.Namespace) -> dict[str, Any]:
    label = str(args.label)
    plist_path = resolve(args.agent_dir) / f"{label}.plist"
    proc = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/{label}"], text=True, capture_output=True)
    return {
        "generated_at_utc": now(),
        "action": "status",
        "passed": True,
        "decision": "STATUS",
        "label": label,
        "plist_path": str(plist_path),
        "plist_exists": plist_path.exists(),
        "launchctl_returncode": proc.returncode,
        "launchctl_stdout_tail": tail(proc.stdout),
        "launchctl_stderr_tail": tail(proc.stderr),
    }


def maybe_launchctl(action: str, label: str, plist_path: Path) -> dict[str, Any]:
    target = f"gui/{os.getuid()}"
    if action == "bootstrap":
        subprocess.run(["launchctl", "bootout", target, str(plist_path)], text=True, capture_output=True)
        cmd = ["launchctl", "bootstrap", target, str(plist_path)]
    elif action == "bootout":
        cmd = ["launchctl", "bootout", target, str(plist_path)]
    else:
        raise ValueError(f"unsupported launchctl action: {action}")
    proc = subprocess.run(cmd, text=True, capture_output=True)
    return {
        "action": action,
        "label": label,
        "cmd": cmd,
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout_tail": tail(proc.stdout),
        "stderr_tail": tail(proc.stderr),
    }


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def tail(text: str, *, lines: int = 20) -> str:
    parts = (text or "").splitlines()
    return "\n".join(parts[-lines:])


def now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
