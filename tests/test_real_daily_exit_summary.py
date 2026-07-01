from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.write_tqqq_real_daily_exit_summary import build_summary, render_markdown


SESSION = "2026-06-29"


def args_for(tmp_path: Path, **overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "session_date": SESSION,
        "out_dir": tmp_path / "daily",
        "broker_dir": tmp_path / "daily" / "broker_real",
        "readiness_root": tmp_path / "readiness",
        "health_out_dir": tmp_path / "health",
        "preflight_out_dir": tmp_path / "preflight",
        "ops_audit_root": tmp_path / "ops_audit",
        "production_root": tmp_path / "production",
        "operator_status_root": tmp_path / "status",
        "evidence_bundle_root": tmp_path / "evidence",
        "launch_preview_root": tmp_path / "launch_preview",
        "run_log": tmp_path / "daily" / "logs" / f"real_runner_{SESSION}_20260629T140000Z.log",
        "launch_preview_status": 0,
        "readiness_status": 0,
        "preflight_status": 0,
        "preflight_check_status": 0,
        "pre_open_ops_audit_status": 0,
        "deployment_artifact_status": 0,
        "model_bundle_status": 0,
        "manifest_status": 0,
        "broker_sync_status": 0,
        "live_status": 0,
        "reconciliation_status": 0,
        "order_blotter_status": 0,
        "daily_check_status": 0,
        "health_status": 0,
        "health_check_status": 0,
        "ops_audit_status": 0,
        "production_audit_status": 0,
        "operator_status": 0,
        "evidence_bundle_status": 0,
        "final_index_status": 0,
        "final_evidence_bundle_status": 0,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_real_daily_exit_summary_clean_when_all_statuses_pass(tmp_path: Path) -> None:
    report = build_summary(args_for(tmp_path))

    assert report["decision"] == "CLEAN_EXIT"
    assert report["first_failure"] == {}
    assert report["next_actions"] == []
    assert report["status_summary"]["broker_sync"] == 0


def test_real_daily_exit_summary_ignores_pre_exit_evidence_bundle_status(tmp_path: Path) -> None:
    report = build_summary(args_for(tmp_path, evidence_bundle_status=2, final_evidence_bundle_status=0))

    assert report["decision"] == "CLEAN_EXIT"
    assert report["first_failure"] == {}
    assert "evidence_bundle" not in report["status_summary"]
    assert report["status_summary"]["final_evidence_bundle"] == 0


def test_real_daily_exit_summary_uses_launcher_exit_priority(tmp_path: Path) -> None:
    run_log = tmp_path / "daily" / "logs" / f"real_runner_{SESSION}_20260629T140000Z.log"
    run_log.parent.mkdir(parents=True)
    run_log.write_text("live_runner_exit_status=22\n", encoding="utf-8")

    report = build_summary(
        args_for(
            tmp_path,
            run_log=run_log,
            broker_sync_status=97,
            live_status=22,
            daily_check_status=3,
        )
    )

    assert report["decision"] == "FAILED_EXIT"
    assert report["first_failure"]["name"] == "broker_sync"
    assert report["first_failure"]["exit_status"] == 97
    assert report["status_summary"]["live_runner"] == 22
    assert report["path_status"]["run_log"]["exists"] is True
    assert any("broker_sync_events" in action for action in report["next_actions"])


def test_real_daily_exit_summary_reports_pre_open_failure_before_broker_stages(tmp_path: Path) -> None:
    report = build_summary(args_for(tmp_path, readiness_status=2, broker_sync_status=97))

    assert report["decision"] == "FAILED_EXIT"
    assert report["first_failure"]["name"] == "readiness"
    assert report["first_failure"]["exit_status"] == 2
    assert report["status_summary"]["broker_sync"] == 97
    assert any("readiness_real" in action for action in report["next_actions"])


def test_real_daily_exit_summary_reports_manifest_failure_before_live_stages(tmp_path: Path) -> None:
    manifest = tmp_path / "daily" / f"daily_run_manifest_{SESSION}.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"mode":"real"}\n', encoding="utf-8")

    report = build_summary(args_for(tmp_path, manifest_status=3, broker_sync_status=97, live_status=22))

    assert report["decision"] == "FAILED_EXIT"
    assert report["first_failure"]["name"] == "manifest"
    assert report["first_failure"]["exit_status"] == 3
    assert report["status_summary"]["broker_sync"] == 97
    assert report["path_status"]["manifest"]["exists"] is True
    assert any("daily_run_manifest" in action for action in report["next_actions"])


def test_real_daily_exit_summary_extracts_readiness_failed_checks(tmp_path: Path) -> None:
    readiness = tmp_path / "readiness" / SESSION / f"readiness_real_{SESSION}.json"
    write_json(
        readiness,
        {
            "passed": False,
            "summary": {"checks": 4, "failed_checks": 1},
            "failed_checks": [{"name": "real_gate_acc_id", "detail": "FUTU_ACC_ID=missing"}],
            "next_actions": ["export FUTU_ACC_ID=..."],
        },
    )

    report = build_summary(args_for(tmp_path, readiness_status=2))

    assert report["paths"]["readiness_report"] == str(readiness)
    diagnostic = report["failure_diagnostics"][0]
    assert diagnostic["source"] == "readiness_report"
    assert diagnostic["passed"] is False
    assert diagnostic["failed_checks"] == [
        {"name": "real_gate_acc_id", "detail": "FUTU_ACC_ID=missing", "status": "", "evidence_path": ""}
    ]
    assert diagnostic["next_actions"] == ["export FUTU_ACC_ID=..."]
    markdown = render_markdown(report)
    assert "## Failure Diagnostics" in markdown
    assert "real_gate_acc_id" in markdown


def test_real_daily_exit_summary_extracts_pre_open_audit_blockers(tmp_path: Path) -> None:
    audit = tmp_path / "ops_audit" / SESSION / f"real_ops_audit_pre_open_{SESSION}.json"
    write_json(
        audit,
        {
            "decision": "NO_GO",
            "summary": {"failed_blockers": 1, "missing_evidence": 1},
            "blockers": [{"name": "readiness_passed", "detail": "failed_checks=real_gate_acc_id"}],
            "missing_evidence": [{"name": "preflight_report_exists", "detail": "missing"}],
            "next_actions": ["bash scripts/run_tqqq_futu_real_preflight.sh " + SESSION],
        },
    )

    report = build_summary(args_for(tmp_path, pre_open_ops_audit_status=1))

    diagnostic = report["failure_diagnostics"][0]
    assert diagnostic["source"] == "pre_open_ops_audit"
    assert diagnostic["decision"] == "NO_GO"
    assert diagnostic["blockers"][0]["name"] == "readiness_passed"
    assert diagnostic["missing_evidence"][0]["name"] == "preflight_report_exists"
    assert "run_tqqq_futu_real_preflight.sh" in diagnostic["next_actions"][0]


def test_real_daily_exit_summary_points_to_expected_evidence_paths(tmp_path: Path) -> None:
    report = build_summary(args_for(tmp_path, order_blotter_status=4))

    assert report["first_failure"]["name"] == "order_blotter"
    assert report["paths"]["order_blotter"].endswith(f"real_order_blotter_{SESSION}.json")
    assert report["paths"]["daily_check"].endswith(f"daily_futu_real_check_{SESSION}.json")
    assert report["path_status"]["order_blotter"]["exists"] is False


def test_real_daily_exit_summary_reports_finalizer_failures_after_core_statuses(tmp_path: Path) -> None:
    report = build_summary(args_for(tmp_path, final_index_status=5, final_evidence_bundle_status=7))

    assert report["decision"] == "FAILED_EXIT"
    assert report["first_failure"]["name"] == "final_index"
    assert report["first_failure"]["exit_status"] == 5
    assert report["status_summary"]["final_evidence_bundle"] == 7
    assert any("write_tqqq_daily_run_index.py" in action for action in report["next_actions"])
