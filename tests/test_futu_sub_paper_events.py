from __future__ import annotations

import json

from scripts.run_tqqq_futu_sub_paper_trade import append_jsonl


def test_append_jsonl_infers_session_date_for_paper_events(tmp_path):
    path = tmp_path / "paper_events_2026-06-29.jsonl"

    append_jsonl(path, {"type": "bootstrap_error", "message": "synthetic"})

    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["session_date"] == "2026-06-29"
    assert row["type"] == "bootstrap_error"
