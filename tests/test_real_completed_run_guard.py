from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.check_tqqq_real_completed_run_guard import build_guard


SESSION = "2026-06-29"


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def args_for(tmp_path: Path, *, allow_rerun: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        session_date=SESSION,
        daily_out_dir=tmp_path / "daily",
        ops_audit_root=tmp_path / "ops",
        evidence_root=tmp_path / "evidence",
        allow_rerun=allow_rerun,
    )


def test_completed_run_guard_clear_when_no_successful_completion_markers_exist(tmp_path: Path) -> None:
    write_json(tmp_path / "evidence" / SESSION / f"real_evidence_bundle_{SESSION}.json", {"decision": "NO_GO"})

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["completed_markers"] == []


def test_completed_run_guard_treats_daily_index_pass_as_diagnostic_not_completion(tmp_path: Path) -> None:
    write_json(tmp_path / "daily" / f"daily_run_index_{SESSION}.json", {"status": "PASS"})

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["completed_markers"] == []
    assert report["diagnostic_markers"] == ["daily_index"]
    assert report["checks"]["daily_index"]["pass"] is True


def test_completed_run_guard_allows_explicit_supervised_rerun(tmp_path: Path) -> None:
    write_json(tmp_path / "ops" / SESSION / f"real_ops_audit_post_run_{SESSION}.json", {"decision": "GO"})

    report = build_guard(args_for(tmp_path, allow_rerun=True))

    assert report["decision"] == "RERUN_ALLOWED"
    assert report["passed"] is True
    assert report["completed_markers"] == ["post_run_ops_audit"]


def test_completed_run_guard_blocks_when_evidence_bundle_complete_exists(tmp_path: Path) -> None:
    write_json(
        tmp_path / "evidence" / SESSION / f"real_evidence_bundle_{SESSION}.json",
        {
            "schema_version": 2,
            "decision": "COMPLETE",
            "passed": True,
            "summary": {"missing_evidence": 0, "failed_blockers": 0},
        },
    )

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "COMPLETED_RUN_EXISTS"
    assert report["passed"] is False
    assert report["completed_markers"] == ["evidence_bundle"]


def test_completed_run_guard_ignores_thin_complete_bundle_marker(tmp_path: Path) -> None:
    write_json(tmp_path / "evidence" / SESSION / f"real_evidence_bundle_{SESSION}.json", {"decision": "COMPLETE"})

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["completed_markers"] == []
    assert report["checks"]["evidence_bundle"]["pass"] is True
