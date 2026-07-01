#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import plistlib
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.check_tqqq_real_env_file_permissions import build_report as build_env_permission_report
from scripts.manage_tqqq_real_launchd_agent import DEFAULT_AGENT_DIR, DEFAULT_ENV_FILE, DEFAULT_LABEL


DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_launchd"
CONFIRMATION_PHRASE = "I_ACCEPT_REAL_TQQQ_TRADING"
LAUNCHD_DISABLED_KEY = "NUGGET_TQQQ_REAL_LAUNCHD_DISABLED"
REAL_GATE_ENV_KEYS = {
    "FUTU_ACC_ID",
    "NUGGET_TQQQ_REAL_DAILY_ENABLED",
    "NUGGET_ALLOW_REAL_TRADING",
    "NUGGET_REAL_TRADING_CONFIRMATION",
}
LAUNCH_ENV_GATE_KEYS = REAL_GATE_ENV_KEYS | {"BROKER_MAX_SUBMIT_ORDERS"}


def main() -> int:
    args = parse_args()
    report = build_status(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check the macOS launchd installation state for TQQQ REAL daily runs.")
    parser.add_argument("--label", default=DEFAULT_LABEL)
    parser.add_argument("--agent-dir", type=Path, default=DEFAULT_AGENT_DIR)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--expected-interval-seconds", type=int, default=300)
    parser.add_argument("--require-installed", action="store_true")
    parser.add_argument("--require-env-file", action="store_true")
    parser.add_argument("--require-loaded", action="store_true")
    parser.add_argument("--skip-launchctl", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def build_status(args: argparse.Namespace) -> dict[str, Any]:
    label = str(args.label)
    agent_dir = resolve(args.agent_dir)
    env_file = resolve(args.env_file)
    plist_path = agent_dir / f"{label}.plist"
    plist, plist_state = read_plist(plist_path)
    launchctl = {} if args.skip_launchctl else launchctl_status(label)
    env_gate_summary = build_env_gate_summary(env_file)
    checks = build_checks(
        label=label,
        plist_path=plist_path,
        plist=plist,
        plist_state=plist_state,
        env_file=env_file,
        env_gate_summary=env_gate_summary,
        expected_interval_seconds=int(args.expected_interval_seconds),
        require_installed=bool(args.require_installed),
        require_env_file=bool(args.require_env_file),
        require_loaded=bool(args.require_loaded),
        launchctl=launchctl,
    )
    failed = [name for name, item in checks.items() if not item["pass"]]
    plist_exists = plist_state != "missing"
    if failed:
        decision = "ATTENTION_REQUIRED"
    elif plist_exists:
        decision = "INSTALLED_OK"
    else:
        decision = "NOT_INSTALLED"
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "label": label,
        "plist_path": str(plist_path),
        "env_file": str(env_file),
        "env_gate_summary": env_gate_summary,
        "passed": not failed,
        "decision": decision,
        "plist_state": plist_state,
        "launchctl": launchctl,
        "checks": checks,
        "failed_checks": failed,
    }


def build_checks(
    *,
    label: str,
    plist_path: Path,
    plist: dict[str, Any],
    plist_state: str,
    env_file: Path,
    env_gate_summary: dict[str, Any],
    expected_interval_seconds: int,
    require_installed: bool,
    require_env_file: bool,
    require_loaded: bool,
    launchctl: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    plist_exists = plist_state != "missing"
    checks["plist_installed"] = check(plist_exists or not require_installed, plist_state, evidence_path=plist_path)
    if plist_exists:
        checks["plist_parse"] = check(plist_state == "ok", plist_state, evidence_path=plist_path)
    if plist_state == "ok":
        env_vars = plist.get("EnvironmentVariables", {}) if isinstance(plist.get("EnvironmentVariables"), dict) else {}
        program_args = plist.get("ProgramArguments", [])
        checks["label_matches"] = check(str(plist.get("Label", "")) == label, str(plist.get("Label", "")), evidence_path=plist_path)
        checks["program_uses_tick_wrapper"] = check(
            program_args == ["/bin/bash", str(ROOT_DIR / "scripts/run_tqqq_real_launchd_tick.sh")],
            str(program_args),
            evidence_path=plist_path,
        )
        checks["working_directory"] = check(str(plist.get("WorkingDirectory", "")) == str(ROOT_DIR), str(plist.get("WorkingDirectory", "")), evidence_path=plist_path)
        checks["start_interval"] = check(
            int(plist.get("StartInterval", 0) or 0) == expected_interval_seconds,
            str(plist.get("StartInterval", "")),
            evidence_path=plist_path,
        )
        checks["run_at_load_false"] = check(plist.get("RunAtLoad") is False, str(plist.get("RunAtLoad", "")), evidence_path=plist_path)
        checks["env_file_points_to_expected"] = check(str(env_vars.get("NUGGET_TQQQ_REAL_ENV_FILE", "")) == str(env_file), str(env_vars.get("NUGGET_TQQQ_REAL_ENV_FILE", "")), evidence_path=plist_path)
        real_gate_keys = sorted(key for key in env_vars if key in REAL_GATE_ENV_KEYS)
        checks["no_real_trading_gates_in_plist"] = check(not real_gate_keys, "keys=" + ",".join(real_gate_keys), evidence_path=plist_path)
        checks["stdout_path_configured"] = check(bool(plist.get("StandardOutPath")), str(plist.get("StandardOutPath", "")), evidence_path=plist_path)
        checks["stderr_path_configured"] = check(bool(plist.get("StandardErrorPath")), str(plist.get("StandardErrorPath", "")), evidence_path=plist_path)
    env_exists = env_file.exists()
    checks["env_file_exists"] = check(env_exists or not require_env_file, "exists" if env_exists else "missing", evidence_path=env_file)
    if env_exists:
        env_report = build_env_permission_report(argparse.Namespace(env_file=env_file, allow_missing=False))
        checks["env_file_permissions"] = check(bool(env_report.get("passed")), ",".join(env_report.get("failed_checks", [])) or "pass", evidence_path=env_file)
        checks["env_file_parse"] = check(bool(env_gate_summary.get("parse_ok")), str(env_gate_summary.get("env_file_state", "")), evidence_path=env_file)
        launchd_disabled = env_gate_summary.get("launchd_disabled", {}) if isinstance(env_gate_summary.get("launchd_disabled"), dict) else {}
        checks["env_launchd_disabled_value_valid"] = check(bool(launchd_disabled.get("valid", False)), str(launchd_disabled.get("state", "")), evidence_path=env_file)
        failed_gates = ",".join(env_gate_summary.get("failed_real_gates", []) or [])
        if not bool(launchd_disabled.get("enabled_for_launch", False)):
            gate_detail = "disabled"
        elif bool(env_gate_summary.get("ready_for_real_launch")):
            gate_detail = "ready"
        else:
            gate_detail = f"failed_gates={failed_gates}" if failed_gates else "not_ready"
        checks["env_real_gates_ready_when_enabled"] = check(
            (not bool(launchd_disabled.get("enabled_for_launch", False))) or bool(env_gate_summary.get("ready_for_real_launch")),
            gate_detail,
            evidence_path=env_file,
        )
    if launchctl:
        checks["launchctl_loaded"] = check((not require_loaded) or int(launchctl.get("returncode", 1)) == 0, f"returncode={launchctl.get('returncode')}")
    return checks


def build_env_gate_summary(env_file: Path) -> dict[str, Any]:
    if not env_file.exists():
        return {
            "env_file": str(env_file),
            "env_file_state": "missing",
            "parse_ok": False,
            "parse_warning_count": 0,
            "parse_warnings": [],
            "launchd_disabled": {
                "state": "missing_env_file",
                "effective_value": "1",
                "valid": True,
                "enabled_for_launch": False,
            },
            "real_gates": build_real_gate_checks({}),
            "failed_real_gates": sorted(LAUNCH_ENV_GATE_KEYS),
            "ready_for_real_launch": False,
        }

    env_values, parse_warnings, read_error = read_env_assignments(env_file)
    parse_ok = read_error == ""
    disabled_state = launchd_disabled_state(env_values)
    real_gates = build_real_gate_checks(env_values)
    failed_real_gates = sorted(name for name, item in real_gates.items() if not item["pass"])
    ready_for_real_launch = (
        parse_ok
        and bool(disabled_state["valid"])
        and bool(disabled_state["enabled_for_launch"])
        and not failed_real_gates
    )
    return {
        "env_file": str(env_file),
        "env_file_state": "ok" if parse_ok else f"unreadable: {read_error}",
        "parse_ok": parse_ok,
        "parse_warning_count": len(parse_warnings),
        "parse_warnings": parse_warnings,
        "launchd_disabled": disabled_state,
        "real_gates": real_gates,
        "failed_real_gates": failed_real_gates,
        "ready_for_real_launch": ready_for_real_launch,
    }


def read_env_assignments(path: Path) -> tuple[dict[str, str], list[dict[str, Any]], str]:
    env_values: dict[str, str] = {}
    warnings: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return {}, [], str(exc)
    for lineno, raw_line in enumerate(lines, start=1):
        line = strip_inline_comment(raw_line).strip()
        if not line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            warnings.append({"line": lineno, "reason": "ignored_non_assignment"})
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key.isidentifier():
            warnings.append({"line": lineno, "reason": "ignored_invalid_key"})
            continue
        env_values[key] = strip_shell_quotes(value.strip())
    return env_values, warnings, ""


def strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    result: list[str] = []
    for char in line:
        if escaped:
            result.append(char)
            escaped = False
            continue
        if char == "\\" and not in_single:
            result.append(char)
            escaped = True
            continue
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            break
        result.append(char)
    return "".join(result)


def strip_shell_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def launchd_disabled_state(env_values: dict[str, str]) -> dict[str, Any]:
    value = env_values.get(LAUNCHD_DISABLED_KEY)
    if value is None:
        return {
            "state": "missing_defaults_to_1",
            "effective_value": "1",
            "valid": True,
            "enabled_for_launch": False,
        }
    if value in {"0", "1"}:
        return {
            "state": f"set_to_{value}",
            "effective_value": value,
            "valid": True,
            "enabled_for_launch": value == "0",
        }
    return {
        "state": "invalid",
        "effective_value": "invalid",
        "valid": False,
        "enabled_for_launch": True,
    }


def build_real_gate_checks(env_values: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        "FUTU_ACC_ID": {
            "pass": bool(env_values.get("FUTU_ACC_ID", "").strip()),
            "detail": "set" if env_values.get("FUTU_ACC_ID", "").strip() else "missing",
        },
        "NUGGET_TQQQ_REAL_DAILY_ENABLED": {
            "pass": env_values.get("NUGGET_TQQQ_REAL_DAILY_ENABLED") == "1",
            "detail": "set_to_1" if env_values.get("NUGGET_TQQQ_REAL_DAILY_ENABLED") == "1" else "missing_or_not_1",
        },
        "NUGGET_ALLOW_REAL_TRADING": {
            "pass": env_values.get("NUGGET_ALLOW_REAL_TRADING") == "1",
            "detail": "set_to_1" if env_values.get("NUGGET_ALLOW_REAL_TRADING") == "1" else "missing_or_not_1",
        },
        "NUGGET_REAL_TRADING_CONFIRMATION": {
            "pass": env_values.get("NUGGET_REAL_TRADING_CONFIRMATION") == CONFIRMATION_PHRASE,
            "detail": "set" if env_values.get("NUGGET_REAL_TRADING_CONFIRMATION") == CONFIRMATION_PHRASE else "missing_or_mismatch",
        },
        "BROKER_MAX_SUBMIT_ORDERS": {
            "pass": is_positive_integer(env_values.get("BROKER_MAX_SUBMIT_ORDERS", "1")),
            "detail": f"value={env_values.get('BROKER_MAX_SUBMIT_ORDERS', '1')}",
        },
    }


def is_positive_integer(value: Any) -> bool:
    text = str(value or "")
    if not text.isdigit():
        return False
    return int(text) > 0


def read_plist(path: Path) -> tuple[dict[str, Any], str]:
    if not path.exists():
        return {}, "missing"
    if path.stat().st_size == 0:
        return {}, "empty"
    try:
        with path.open("rb") as handle:
            value = plistlib.load(handle)
    except Exception as exc:
        return {}, f"unreadable: {exc}"
    if not isinstance(value, dict):
        return {}, "not_dict"
    return value, "ok"


def launchctl_status(label: str) -> dict[str, Any]:
    proc = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/{label}"], text=True, capture_output=True)
    return {
        "returncode": proc.returncode,
        "stdout_tail": tail(proc.stdout),
        "stderr_tail": tail(proc.stderr),
    }


def tail(text: str, *, lines: int = 20) -> str:
    parts = (text or "").splitlines()
    return "\n".join(parts[-lines:])


def check(pass_: bool, detail: str, *, evidence_path: Path | None = None) -> dict[str, Any]:
    return {"pass": bool(pass_), "detail": detail, "evidence_path": str(evidence_path) if evidence_path else ""}


if __name__ == "__main__":
    raise SystemExit(main())
