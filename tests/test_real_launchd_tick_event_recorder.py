from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.record_tqqq_real_launchd_tick_event import build_event, write_event


SESSION = "2026-06-29"


def args_for(tmp_path: Path, *, event: str = "outside_launch_window", decision: str = "SKIP") -> argparse.Namespace:
    return argparse.Namespace(
        session_date=SESSION,
        out_root=tmp_path,
        event=event,
        decision=decision,
        detail="time=0800 window=0920-0935",
        exit_status=0,
        env_file=tmp_path / "env",
        kill_switch_path=tmp_path / "kill.json",
        ny_time="0800",
        launch_window="0920-0935",
        extra_json='{"source":"test"}',
    )


def test_launchd_tick_event_recorder_writes_jsonl_latest_json_and_md(tmp_path: Path) -> None:
    event = build_event(args_for(tmp_path))
    outputs = write_event(event, tmp_path, SESSION)

    jsonl = Path(outputs["jsonl"])
    latest_json = Path(outputs["latest_json"])
    latest_md = Path(outputs["latest_md"])

    assert jsonl.exists()
    assert latest_json.exists()
    assert latest_md.exists()
    row = json.loads(jsonl.read_text(encoding="utf-8").strip())
    latest = json.loads(latest_json.read_text(encoding="utf-8"))
    assert row["event"] == "outside_launch_window"
    assert latest["decision"] == "SKIP"
    assert latest["extra"]["source"] == "test"
    assert "outside_launch_window" in latest_md.read_text(encoding="utf-8")


def test_launchd_tick_event_recorder_appends_events(tmp_path: Path) -> None:
    first = build_event(args_for(tmp_path, event="launchd_disabled"))
    second = build_event(args_for(tmp_path, event="kill_switch_active"))

    write_event(first, tmp_path, SESSION)
    write_event(second, tmp_path, SESSION)

    rows = [json.loads(line) for line in (tmp_path / f"real_launchd_tick_events_{SESSION}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in rows] == ["launchd_disabled", "kill_switch_active"]
