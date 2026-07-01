from __future__ import annotations

import argparse
from pathlib import Path

from scripts.check_tqqq_real_partial_outputs_guard import build_guard


SESSION = "2026-06-29"


def args_for(tmp_path: Path, *, allow_partial_rerun: bool = False) -> argparse.Namespace:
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
        current_run_log=None,
        allow_partial_rerun=allow_partial_rerun,
    )


def test_partial_outputs_guard_clear_when_no_daily_files_exist(tmp_path: Path) -> None:
    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["existing_outputs"] == {}


def test_partial_outputs_guard_blocks_existing_calc_logs_and_orders(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    (daily / f"calc_logs_{SESSION}.jsonl").parent.mkdir(parents=True)
    (daily / f"calc_logs_{SESSION}.jsonl").write_text('{"type":"started"}\n', encoding="utf-8")
    (daily / f"paper_orders_{SESSION}.csv").write_text("order_id\n", encoding="utf-8")

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "PARTIAL_OUTPUTS_EXIST"
    assert report["passed"] is False
    assert set(report["existing_outputs"]) == {"calc_logs", "local_orders"}


def test_partial_outputs_guard_ignores_empty_log_dir_but_blocks_nonempty_run_log(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    (daily / "logs").mkdir(parents=True)

    clear = build_guard(args_for(tmp_path))

    assert clear["decision"] == "CLEAR"

    (daily / "logs" / f"real_runner_{SESSION}_20260629T140000Z.log").write_text("started\n", encoding="utf-8")

    blocked = build_guard(args_for(tmp_path))

    assert blocked["decision"] == "PARTIAL_OUTPUTS_EXIST"
    assert blocked["passed"] is False
    assert set(blocked["existing_outputs"]) == {"run_logs"}
    assert blocked["existing_outputs"]["run_logs"]["nonempty_file_count"] == 1


def test_partial_outputs_guard_allows_only_current_launcher_run_log(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    run_log = daily / "logs" / f"real_runner_{SESSION}_20260629T140000Z.log"
    run_log.parent.mkdir(parents=True)
    run_log.write_text("started\n", encoding="utf-8")
    args = args_for(tmp_path)
    args.current_run_log = run_log

    report = build_guard(args)

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["existing_outputs"] == {}


def test_partial_outputs_guard_still_blocks_old_run_log_when_current_log_is_allowed(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    current_log = daily / "logs" / f"real_runner_{SESSION}_20260629T140000Z.log"
    old_log = daily / "logs" / f"real_runner_{SESSION}_20260629T130000Z.log"
    current_log.parent.mkdir(parents=True)
    current_log.write_text("started\n", encoding="utf-8")
    old_log.write_text("older failed run\n", encoding="utf-8")
    args = args_for(tmp_path)
    args.current_run_log = current_log

    report = build_guard(args)

    assert report["decision"] == "PARTIAL_OUTPUTS_EXIST"
    assert report["passed"] is False
    assert set(report["existing_outputs"]) == {"run_logs"}
    assert report["existing_outputs"]["run_logs"]["nonempty_file_count"] == 1


def test_partial_outputs_guard_allows_supervised_partial_rerun(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    broker = daily / "broker_real"
    broker.mkdir(parents=True)
    (broker / f"futu_real_submit_results_{SESSION}.csv").write_text("ret\n", encoding="utf-8")

    report = build_guard(args_for(tmp_path, allow_partial_rerun=True))

    assert report["decision"] == "PARTIAL_RERUN_ALLOWED"
    assert report["passed"] is True
    assert set(report["existing_outputs"]) == {"broker_submit_results"}


def test_partial_outputs_guard_blocks_existing_exit_summary(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    daily.mkdir(parents=True)
    (daily / f"real_daily_exit_summary_{SESSION}.json").write_text('{"decision":"FAILED_EXIT"}\n', encoding="utf-8")

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "PARTIAL_OUTPUTS_EXIST"
    assert report["passed"] is False
    assert set(report["existing_outputs"]) == {"real_daily_exit_summary_json"}


def test_partial_outputs_guard_blocks_external_preflight_archive(tmp_path: Path) -> None:
    preflight = tmp_path / "preflight" / SESSION
    preflight.mkdir(parents=True)
    (preflight / f"real_preflight_check_{SESSION}.json").write_text('{"decision":"PASS"}\n', encoding="utf-8")

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["existing_outputs"] == {}
    assert set(report["diagnostic_outputs"]) == {"preflight_archive_check_json"}
    assert report["checks"]["preflight_archive_check_json"] == {
        "pass": True,
        "detail": str(preflight / f"real_preflight_check_{SESSION}.json") + " diagnostic_only=true",
    }


def test_partial_outputs_guard_blocks_external_ops_audit_and_evidence_bundle(tmp_path: Path) -> None:
    ops_audit = tmp_path / "ops_audit" / SESSION
    evidence = tmp_path / "evidence" / SESSION
    ops_audit.mkdir(parents=True)
    evidence.mkdir(parents=True)
    (ops_audit / f"real_ops_audit_pre_open_{SESSION}.json").write_text('{"decision":"GO"}\n', encoding="utf-8")
    (evidence / f"real_evidence_bundle_{SESSION}.json").write_text('{"decision":"NO_GO"}\n', encoding="utf-8")

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["existing_outputs"] == {}
    assert set(report["diagnostic_outputs"]) == {"evidence_bundle_json", "pre_open_ops_audit_json"}


def test_partial_outputs_guard_allows_supervised_rerun_with_external_evidence(tmp_path: Path) -> None:
    readiness = tmp_path / "readiness" / SESSION
    readiness.mkdir(parents=True)
    (readiness / f"readiness_real_{SESSION}.md").write_text("# readiness\n", encoding="utf-8")

    report = build_guard(args_for(tmp_path, allow_partial_rerun=True))

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["existing_outputs"] == {}
    assert set(report["diagnostic_outputs"]) == {"readiness_md"}


def test_partial_outputs_guard_reports_pretrade_checklist_as_diagnostic(tmp_path: Path) -> None:
    pretrade = tmp_path / "pretrade" / SESSION
    pretrade.mkdir(parents=True)
    (pretrade / f"real_pretrade_checklist_{SESSION}.json").write_text(
        '{"decision":"PRETRADE_NO_GO","broker_calls_executed":false}\n',
        encoding="utf-8",
    )
    (pretrade / f"real_pretrade_checklist_{SESSION}.md").write_text("# pretrade\n", encoding="utf-8")
    (pretrade / f"real_pretrade_checklist_bundle_link_{SESSION}.json").write_text(
        '{"hash_matches":true}\n',
        encoding="utf-8",
    )
    (pretrade / f"real_pretrade_checklist_bundle_link_{SESSION}.md").write_text(
        "# pretrade bundle link\n",
        encoding="utf-8",
    )

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["existing_outputs"] == {}
    assert set(report["diagnostic_outputs"]) == {
        "pretrade_checklist_json",
        "pretrade_checklist_md",
        "pretrade_checklist_bundle_link_json",
        "pretrade_checklist_bundle_link_md",
    }
    assert report["checks"]["pretrade_checklist_json"] == {
        "pass": True,
        "detail": str(pretrade / f"real_pretrade_checklist_{SESSION}.json") + " diagnostic_only=true",
    }
    assert report["diagnostic_outputs"]["pretrade_checklist_json"]["report_fields"] == {
        "broker_calls_executed": False,
        "decision": "PRETRADE_NO_GO",
    }
    assert report["diagnostic_outputs"]["pretrade_checklist_bundle_link_json"]["report_fields"] == {
        "hash_matches": True,
    }


def test_partial_outputs_guard_reports_daily_launch_refusal_as_diagnostic(tmp_path: Path) -> None:
    launch_refusal = tmp_path / "launch_refusal" / SESSION
    launch_refusal.mkdir(parents=True)
    (launch_refusal / f"real_daily_launch_refusal_{SESSION}.json").write_text(
        '{"passed":false,"refusal":{"kind":"daily_launch","reason_code":"missing_gate","broker_calls_executed":false}}\n',
        encoding="utf-8",
    )

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "CLEAR"
    assert report["passed"] is True
    assert report["existing_outputs"] == {}
    assert set(report["diagnostic_outputs"]) == {"daily_launch_refusal_json"}
    assert report["diagnostic_outputs"]["daily_launch_refusal_json"]["report_fields"] == {
        "passed": False,
        "refusal_broker_calls_executed": False,
        "refusal_kind": "daily_launch",
        "refusal_reason_code": "missing_gate",
    }


def test_partial_outputs_guard_archivable_diagnostics_do_not_mask_real_daily_outputs(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    status = tmp_path / "status" / SESSION
    daily.mkdir(parents=True)
    status.mkdir(parents=True)
    (daily / f"calc_logs_{SESSION}.jsonl").write_text('{"type":"started"}\n', encoding="utf-8")
    (status / f"real_daily_status_{SESSION}.json").write_text('{"decision":"PRE_OPEN_NO_GO"}\n', encoding="utf-8")

    report = build_guard(args_for(tmp_path))

    assert report["decision"] == "PARTIAL_OUTPUTS_EXIST"
    assert set(report["existing_outputs"]) == {"calc_logs"}
    assert set(report["diagnostic_outputs"]) == {"real_daily_status_json"}
