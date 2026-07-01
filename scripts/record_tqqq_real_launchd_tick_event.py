#!/usr/bin/env python3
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
DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_launchd"


def main() -> int:
    args = parse_args()
    event = build_event(args)
    outputs = write_event(event, resolve(args.out_root, DEFAULT_OUT_ROOT), str(args.session_date))
    print(json.dumps({"event": event["event"], "decision": event["decision"], "outputs": outputs}, indent=2, sort_keys=True))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Append one structured launchd tick event for TQQQ REAL automation.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--event", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--detail", default="")
    parser.add_argument("--exit-status", type=int, default=0)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--kill-switch-path", type=Path)
    parser.add_argument("--ny-time", default="")
    parser.add_argument("--launch-window", default="")
    parser.add_argument("--extra-json", default="")
    return parser.parse_args()


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def build_event(args: argparse.Namespace) -> dict[str, Any]:
    extra = parse_extra_json(str(args.extra_json or ""))
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": str(args.session_date),
        "event": str(args.event),
        "decision": str(args.decision),
        "detail": str(args.detail or ""),
        "exit_status": int(args.exit_status or 0),
        "pid": int(os.getpid()),
        "cwd": str(ROOT_DIR),
        "env_file": str(resolve(args.env_file, Path(""))) if args.env_file else "",
        "kill_switch_path": str(resolve(args.kill_switch_path, Path(""))) if args.kill_switch_path else "",
        "ny_time": str(args.ny_time or ""),
        "launch_window": str(args.launch_window or ""),
        "extra": extra,
    }


def parse_extra_json(value: str) -> Any:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {"raw": value, "parse_error": "json_decode_error"}
    return parsed


def write_event(event: dict[str, Any], out_root: Path, session_date: str) -> dict[str, str]:
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_root / f"real_launchd_tick_events_{session_date}.jsonl"
    latest_json_path = out_root / f"real_launchd_tick_latest_{session_date}.json"
    latest_md_path = out_root / f"real_launchd_tick_latest_{session_date}.md"
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
    latest_json_path.write_text(json.dumps(event, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    latest_md_path.write_text(render_markdown(event, jsonl_path), encoding="utf-8")
    return {
        "jsonl": str(jsonl_path),
        "latest_json": str(latest_json_path),
        "latest_md": str(latest_md_path),
    }


def render_markdown(event: dict[str, Any], jsonl_path: Path) -> str:
    lines = [
        "# TQQQ REAL Launchd Tick Latest Event",
        "",
        f"- generated_at_utc: `{event['generated_at_utc']}`",
        f"- session_date: `{event['session_date']}`",
        f"- event: `{event['event']}`",
        f"- decision: `{event['decision']}`",
        f"- detail: `{event['detail']}`",
        f"- exit_status: `{event['exit_status']}`",
        f"- ny_time: `{event['ny_time']}`",
        f"- launch_window: `{event['launch_window']}`",
        f"- env_file: `{event['env_file']}`",
        f"- kill_switch_path: `{event['kill_switch_path']}`",
        f"- event_log: `{jsonl_path}`",
    ]
    if event.get("extra"):
        lines.extend(["", "## Extra", "", "```json", json.dumps(event["extra"], indent=2, sort_keys=True), "```"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
