from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.check_tqqq_real_launchd_tick_events import build_check
from scripts.record_tqqq_real_launchd_tick_event import build_event, write_event


SESSION = "2026-06-29"


def args_for(tmp_path: Path, *, require_event: bool = False, allow_refuse: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        session_date=SESSION,
        out_root=tmp_path,
        events_jsonl=None,
        latest_json=None,
        require_event=require_event,
        allow_refuse=allow_refuse,
    )


def event_args(tmp_path: Path, *, event: str, decision: str) -> argparse.Namespace:
    return argparse.Namespace(
        session_date=SESSION,
        out_root=tmp_path,
        event=event,
        decision=decision,
        detail="detail",
        exit_status=0,
        env_file=tmp_path / "env",
        kill_switch_path=tmp_path / "kill",
        ny_time="0800",
        launch_window="0920-0935",
        extra_json="",
    )


def test_launchd_tick_event_checker_passes_when_events_are_missing_but_not_required(tmp_path: Path) -> None:
    report = build_check(args_for(tmp_path))

    assert report["passed"] is True
    assert report["summary"]["event_count"] == 0
    assert report["checks"]["events_present"]["pass"] is True


def test_launchd_tick_event_checker_needs_evidence_when_required_event_missing(tmp_path: Path) -> None:
    report = build_check(args_for(tmp_path, require_event=True))

    assert report["passed"] is False
    assert report["decision"] == "NEEDS_EVIDENCE"
    assert report["failed_checks"] == ["events_present", "latest_present"]


def test_launchd_tick_event_checker_passes_for_skip_event(tmp_path: Path) -> None:
    event = build_event(event_args(tmp_path, event="outside_launch_window", decision="SKIP"))
    write_event(event, tmp_path, SESSION)

    report = build_check(args_for(tmp_path, require_event=True))

    assert report["passed"] is True
    assert report["summary"]["event_count"] == 1
    assert report["summary"]["last_event"]["event"] == "outside_launch_window"


def test_launchd_tick_event_checker_fails_on_latest_refuse_event(tmp_path: Path) -> None:
    event = build_event(event_args(tmp_path, event="market_calendar_error", decision="REFUSE"))
    write_event(event, tmp_path, SESSION)

    report = build_check(args_for(tmp_path, require_event=True))

    assert report["passed"] is False
    assert "latest_not_error" in report["failed_checks"]
    assert report["blockers"][0]["name"] == "latest_not_error"


def test_launchd_tick_event_checker_fails_on_latest_exit_nonzero_event(tmp_path: Path) -> None:
    event = build_event(event_args(tmp_path, event="real_daily_runner_finished", decision="EXIT_NONZERO"))
    write_event(event, tmp_path, SESSION)

    report = build_check(args_for(tmp_path, require_event=True, allow_refuse=True))

    assert report["passed"] is False
    assert report["decision"] == "ATTENTION_REQUIRED"
    assert "latest_not_error" in report["failed_checks"]
    assert report["blockers"][0]["detail"] == "latest_decision=EXIT_NONZERO latest_event=real_daily_runner_finished"


def test_launchd_tick_event_checker_detects_latest_mismatch(tmp_path: Path) -> None:
    event = build_event(event_args(tmp_path, event="outside_launch_window", decision="SKIP"))
    write_event(event, tmp_path, SESSION)
    latest = tmp_path / f"real_launchd_tick_latest_{SESSION}.json"
    payload = json.loads(latest.read_text(encoding="utf-8"))
    payload["event"] = "different"
    latest.write_text(json.dumps(payload), encoding="utf-8")

    report = build_check(args_for(tmp_path, require_event=True))

    assert report["passed"] is False
    assert "latest_matches_last_event" in report["failed_checks"]
