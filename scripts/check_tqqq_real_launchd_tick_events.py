#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
NY_TZ = ZoneInfo("America/New_York")
DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_launchd"
MISSING_CHECKS = {"events_present", "latest_present"}


def main() -> int:
    args = parse_args()
    report = build_check(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check structured TQQQ REAL launchd tick events for one session date.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--events-jsonl", type=Path)
    parser.add_argument("--latest-json", type=Path)
    parser.add_argument("--require-event", action="store_true")
    parser.add_argument("--allow-refuse", action="store_true")
    return parser.parse_args()


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def build_check(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    out_root = resolve(args.out_root, DEFAULT_OUT_ROOT)
    events_path = resolve(args.events_jsonl, out_root / f"real_launchd_tick_events_{session_date}.jsonl")
    latest_path = resolve(args.latest_json, out_root / f"real_launchd_tick_latest_{session_date}.json")
    events, events_state = read_events(events_path)
    latest, latest_state = read_json(latest_path)
    checks = build_checks(
        session_date,
        events_path=events_path,
        latest_path=latest_path,
        events=events,
        events_state=events_state,
        latest=latest,
        latest_state=latest_state,
        require_event=bool(args.require_event),
        allow_refuse=bool(args.allow_refuse),
    )
    failed = [name for name, item in checks.items() if not item["pass"]]
    last_event = events[-1] if events else latest if latest else {}
    missing_only = set(failed).issubset(MISSING_CHECKS)
    decision = "PASS" if not failed else "NEEDS_EVIDENCE" if missing_only else "ATTENTION_REQUIRED"
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "passed": not failed,
        "decision": decision,
        "events_jsonl": str(events_path),
        "latest_json": str(latest_path),
        "summary": {
            "event_count": int(len(events)),
            "decision_counts": dict(Counter(str(event.get("decision", "")) for event in events)),
            "last_event": last_event,
        },
        "checks": checks,
        "failed_checks": failed,
        "blockers": summarize_failed_checks(checks, [name for name in failed if name not in MISSING_CHECKS]),
        "missing_evidence": summarize_failed_checks(checks, [name for name in failed if name in MISSING_CHECKS]),
    }


def build_checks(
    session_date: str,
    *,
    events_path: Path,
    latest_path: Path,
    events: list[dict[str, Any]],
    events_state: str,
    latest: dict[str, Any],
    latest_state: str,
    require_event: bool,
    allow_refuse: bool,
) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    events_exists = events_state != "missing"
    checks["events_present"] = check(events_exists or not require_event, events_state, evidence_path=events_path)
    if events_exists:
        checks["events_parse"] = check(events_state == "ok", events_state, evidence_path=events_path)
    latest_exists = latest_state != "missing"
    checks["latest_present"] = check(latest_exists or not require_event, latest_state, evidence_path=latest_path)
    if latest_exists:
        checks["latest_parse"] = check(latest_state == "ok", latest_state, evidence_path=latest_path)
    scoped = events if events else ([latest] if latest else [])
    if scoped:
        session_mismatches = [event.get("session_date") for event in scoped if str(event.get("session_date", "")) != session_date]
        checks["session_date_matches"] = check(not session_mismatches, "mismatches=" + ",".join(map(str, session_mismatches)))
        latest_event = scoped[-1]
        bad_decisions = {"EXIT_NONZERO"} if allow_refuse else {"REFUSE", "EXIT_NONZERO"}
        checks["latest_not_error"] = check(
            str(latest_event.get("decision", "")) not in bad_decisions,
            f"latest_decision={latest_event.get('decision', '')} latest_event={latest_event.get('event', '')}",
        )
        if events and latest:
            checks["latest_matches_last_event"] = check(
                comparable_event(latest) == comparable_event(events[-1]),
                f"latest={latest.get('event', '')} last={events[-1].get('event', '')}",
            )
    return checks


def summarize_failed_checks(checks: dict[str, dict[str, Any]], names: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for name in names:
        item = checks.get(name, {})
        rows.append(
            {
                "name": name,
                "detail": str(item.get("detail", "")),
                "evidence_path": str(item.get("evidence_path", "")),
            }
        )
    return rows


def comparable_event(event: dict[str, Any]) -> dict[str, Any]:
    return {
        key: event.get(key)
        for key in [
            "generated_at_utc",
            "session_date",
            "event",
            "decision",
            "detail",
            "exit_status",
            "ny_time",
            "launch_window",
        ]
    }


def read_events(path: Path) -> tuple[list[dict[str, Any]], str]:
    if not path.exists():
        return [], "missing"
    if path.stat().st_size == 0:
        return [], "empty"
    events: list[dict[str, Any]] = []
    try:
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                return [], f"line_{index}_not_object"
            events.append(value)
    except Exception as exc:
        return [], f"unreadable: {exc}"
    return events, "ok"


def read_json(path: Path) -> tuple[dict[str, Any], str]:
    if not path.exists():
        return {}, "missing"
    if path.stat().st_size == 0:
        return {}, "empty"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, f"unreadable: {exc}"
    if not isinstance(value, dict):
        return {}, "not_object"
    return value, "ok"


def check(pass_: bool, detail: str, *, evidence_path: Path | None = None) -> dict[str, Any]:
    return {"pass": bool(pass_), "detail": detail, "evidence_path": str(evidence_path) if evidence_path else ""}


if __name__ == "__main__":
    raise SystemExit(main())
