from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.archive_tqqq_real_rerun_outputs import build_archive


SESSION = "2026-06-29"


def args_for(tmp_path: Path, *, archive_id: str = "archive_test") -> argparse.Namespace:
    return argparse.Namespace(
        session_date=SESSION,
        daily_out_dir=tmp_path / "daily",
        launch_preview_root=tmp_path / "launch_preview",
        readiness_root=tmp_path / "readiness",
        pretrade_root=tmp_path / "pretrade",
        launch_refusal_root=tmp_path / "launch_refusal",
        preflight_root=tmp_path / "preflight",
        health_root=tmp_path / "health",
        ops_audit_root=tmp_path / "ops_audit",
        production_root=tmp_path / "production",
        status_root=tmp_path / "status",
        evidence_root=tmp_path / "evidence",
        archive_root=tmp_path / "archives",
        archive_id=archive_id,
        reason="test",
        dry_run=False,
    )


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_rerun_archive_noops_when_no_existing_outputs(tmp_path: Path) -> None:
    report = build_archive(args_for(tmp_path))

    assert report["decision"] == "NO_ARCHIVE_NEEDED"
    assert report["passed"] is True
    assert report["archive_dir"] is None
    assert report["entries"] == []


def test_rerun_archive_copies_daily_logs_orders_and_external_evidence(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    ops_audit = tmp_path / "ops_audit" / SESSION
    pretrade = tmp_path / "pretrade" / SESSION
    (daily / f"calc_logs_{SESSION}.jsonl").parent.mkdir(parents=True)
    (daily / f"calc_logs_{SESSION}.jsonl").write_text('{"event":"calc"}\n', encoding="utf-8")
    (daily / f"paper_orders_{SESSION}.csv").write_text("order_id\n1\n", encoding="utf-8")
    write_json(ops_audit / f"real_ops_audit_pre_open_{SESSION}.json", {"decision": "GO"})
    write_json(pretrade / f"real_pretrade_checklist_bundle_link_{SESSION}.json", {"hash_matches": True})
    (pretrade / f"real_pretrade_checklist_bundle_link_{SESSION}.md").write_text(
        "# pretrade bundle link\n",
        encoding="utf-8",
    )

    report = build_archive(args_for(tmp_path))

    assert report["decision"] == "ARCHIVED_EXISTING_OUTPUTS"
    assert report["existing_output_keys"] == [
        "calc_logs",
        "local_orders",
        "pre_open_ops_audit_json",
        "pretrade_checklist_bundle_link_json",
        "pretrade_checklist_bundle_link_md",
    ]
    archive_dir = Path(str(report["archive_dir"]))
    assert (archive_dir / "files" / "calc_logs" / f"calc_logs_{SESSION}.jsonl").read_text(encoding="utf-8") == '{"event":"calc"}\n'
    assert (archive_dir / "files" / "local_orders" / f"paper_orders_{SESSION}.csv").read_text(encoding="utf-8") == "order_id\n1\n"
    assert (archive_dir / "files" / "pre_open_ops_audit_json" / f"real_ops_audit_pre_open_{SESSION}.json").exists()
    assert (
        archive_dir
        / "files"
        / "pretrade_checklist_bundle_link_json"
        / f"real_pretrade_checklist_bundle_link_{SESSION}.json"
    ).exists()
    assert (
        archive_dir
        / "files"
        / "pretrade_checklist_bundle_link_md"
        / f"real_pretrade_checklist_bundle_link_{SESSION}.md"
    ).exists()
    manifest = json.loads((archive_dir / f"rerun_archive_manifest_{SESSION}.json").read_text(encoding="utf-8"))
    assert manifest["decision"] == "ARCHIVED_EXISTING_OUTPUTS"
    assert {entry["source_key"] for entry in manifest["entries"]} == {
        "calc_logs",
        "local_orders",
        "pre_open_ops_audit_json",
        "pretrade_checklist_bundle_link_json",
        "pretrade_checklist_bundle_link_md",
    }
    assert all(entry["source_sha256"] == entry["archived_sha256"] for entry in manifest["entries"])


def test_rerun_archive_records_completed_markers_before_supervised_rerun(tmp_path: Path) -> None:
    write_json(
        tmp_path / "evidence" / SESSION / f"real_evidence_bundle_{SESSION}.json",
        {
            "schema_version": 2,
            "decision": "COMPLETE",
            "passed": True,
            "summary": {"missing_evidence": 0, "failed_blockers": 0},
        },
    )

    report = build_archive(args_for(tmp_path))

    assert report["decision"] == "ARCHIVED_EXISTING_OUTPUTS"
    assert report["completed_markers"] == ["evidence_bundle"]
    assert report["existing_output_keys"] == ["evidence_bundle_json"]
    archived = Path(str(report["archive_dir"])) / "files" / "evidence_bundle_json" / f"real_evidence_bundle_{SESSION}.json"
    assert json.loads(archived.read_text(encoding="utf-8"))["decision"] == "COMPLETE"


def test_rerun_archive_archives_thin_complete_bundle_without_completed_marker(tmp_path: Path) -> None:
    write_json(tmp_path / "evidence" / SESSION / f"real_evidence_bundle_{SESSION}.json", {"decision": "COMPLETE"})

    report = build_archive(args_for(tmp_path))

    assert report["decision"] == "ARCHIVED_EXISTING_OUTPUTS"
    assert report["completed_markers"] == []
    assert report["existing_output_keys"] == ["evidence_bundle_json"]
    assert report["completed_run_guard"]["completed_markers"] == []


def test_rerun_archive_allocates_unique_directory(tmp_path: Path) -> None:
    (tmp_path / "daily" / f"calc_logs_{SESSION}.jsonl").parent.mkdir(parents=True)
    (tmp_path / "daily" / f"calc_logs_{SESSION}.jsonl").write_text("one\n", encoding="utf-8")
    first = build_archive(args_for(tmp_path))
    second = build_archive(args_for(tmp_path))

    assert first["archive_dir"] != second["archive_dir"]
    assert str(second["archive_dir"]).endswith("archive_test_001")
