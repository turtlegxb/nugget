#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_KILL_SWITCH_PATH = ROOT_DIR / "data/live/tqqq_real_kill_switch/REAL_TRADING_DISABLED.json"
CONFIRM_CLEAR = "I_ACCEPT_CLEARING_TQQQ_REAL_KILL_SWITCH"


def main() -> int:
    args = parse_args()
    if args.action == "activate":
        report = activate_switch(args)
    elif args.action == "clear":
        report = clear_switch(args)
    else:
        report = build_check(args.kill_switch_path)
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.action == "check":
        return 0 if report["passed"] else 1
    return 0 if report.get("passed", False) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check or manage the global TQQQ REAL trading kill switch.")
    parser.add_argument("action", choices=("check", "activate", "clear"), nargs="?", default="check")
    parser.add_argument("--kill-switch-path", type=Path, default=DEFAULT_KILL_SWITCH_PATH)
    parser.add_argument("--reason", default="")
    parser.add_argument("--operator", default=os.environ.get("USER", ""))
    parser.add_argument("--confirm-clear", default="")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def build_check(path: Path) -> dict[str, Any]:
    kill_switch_path = resolve(path)
    exists = kill_switch_path.exists()
    payload, state = read_payload(kill_switch_path) if exists else ({}, "missing")
    active = bool(exists)
    return {
        "generated_at_utc": now(),
        "kill_switch_path": str(kill_switch_path),
        "active": active,
        "passed": not active,
        "decision": "KILL_SWITCH_ACTIVE" if active else "CLEAR",
        "state": state,
        "payload": payload,
    }


def activate_switch(args: argparse.Namespace) -> dict[str, Any]:
    path = resolve(args.kill_switch_path)
    reason = str(args.reason or "").strip()
    if not reason:
        return {
            "generated_at_utc": now(),
            "kill_switch_path": str(path),
            "passed": False,
            "decision": "REFUSED",
            "reason": "activation requires --reason",
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "activated_at_utc": now(),
        "operator": str(args.operator or ""),
        "reason": reason,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "generated_at_utc": now(),
        "kill_switch_path": str(path),
        "passed": True,
        "decision": "ACTIVATED",
        "payload": payload,
    }


def clear_switch(args: argparse.Namespace) -> dict[str, Any]:
    path = resolve(args.kill_switch_path)
    if str(args.confirm_clear) != CONFIRM_CLEAR:
        return {
            "generated_at_utc": now(),
            "kill_switch_path": str(path),
            "passed": False,
            "decision": "REFUSED",
            "reason": f"set --confirm-clear {CONFIRM_CLEAR}",
        }
    existed = path.exists()
    if existed:
        path.unlink()
    return {
        "generated_at_utc": now(),
        "kill_switch_path": str(path),
        "passed": True,
        "decision": "CLEARED",
        "removed": existed,
    }


def read_payload(path: Path) -> tuple[dict[str, Any], str]:
    if not path.exists():
        return {}, "missing"
    if path.is_dir():
        return {}, "path_is_directory"
    if path.stat().st_size == 0:
        return {}, "empty_file"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"raw": safe_read_text(path)}, f"unreadable_json: {exc}"
    if not isinstance(value, dict):
        return {"value": value}, "json_not_object"
    return value, "ok"


def safe_read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:2000]
    except Exception:
        return ""


def now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
