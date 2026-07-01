from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Sequence

from scripts.run_tqqq_real_pretrade_checklist import (
    attach_post_write_bundle_link_pointer,
    build_checklist,
    build_post_write_bundle_link_report,
    post_write_evidence_bundle_command,
    render_markdown,
    sha256_file,
)


SESSION = "2026-06-29"


def args_for(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        session_date=SESSION,
        out_root=tmp_path / "checklist_root",
        out_dir=tmp_path / "checklist",
        readiness_root=tmp_path / "readiness",
        launch_preview_root=tmp_path / "launch_preview",
        production_root=tmp_path / "production",
        status_root=tmp_path / "status",
        evidence_root=tmp_path / "evidence",
        launchd_label="com.nugget.tqqq.real-daily",
        launchd_agent_dir=tmp_path / "launchd_agents",
        launchd_env_file=tmp_path / "config" / "tqqq_real_launchd.env",
        python="python",
    )


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_real_env(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1",
                "export NUGGET_TQQQ_REAL_DAILY_ENABLED=1",
                "export NUGGET_ALLOW_REAL_TRADING=1",
                "export NUGGET_REAL_TRADING_CONFIRMATION=I_ACCEPT_REAL_TQQQ_TRADING",
                "export FUTU_ACC_ID=12345678",
                "export BROKER_MAX_SUBMIT_ORDERS=1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    path.chmod(0o600)


def fake_runner_for(tmp_path: Path, *, readiness_passed: bool, launch_ready: bool, status_decision: str):
    def runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        script = str(command[1])
        session = str(command[command.index("--session-date") + 1])
        if script.endswith("check_tqqq_live_readiness.py"):
            root = Path(command[command.index("--out-root") + 1])
            payload: dict[str, object] = {"mode": "real", "passed": readiness_passed}
            if not readiness_passed:
                payload["failed_checks"] = [
                    {"name": "real_gate_acc_id", "detail": "FUTU_ACC_ID=missing"},
                    {"name": "real_gate_daily_enabled", "detail": "NUGGET_TQQQ_REAL_DAILY_ENABLED="},
                ]
                payload["next_actions"] = [
                    "export FUTU_ACC_ID=... NUGGET_TQQQ_REAL_DAILY_ENABLED=1 NUGGET_ALLOW_REAL_TRADING=1"
                ]
            write_json(root / session / f"readiness_real_{session}.json", payload)
            return completed(command, 0 if readiness_passed else 2, {"passed": readiness_passed})
        if script.endswith("preview_tqqq_real_daily_launch.py"):
            root = Path(command[command.index("--out-root") + 1])
            decision = "READY_TO_LAUNCH" if launch_ready else "NO_GO"
            write_json(root / session / f"real_launch_preview_{session}.json", {"decision": decision, "passed": launch_ready})
            return completed(command, 0 if launch_ready else 1, {"decision": decision})
        if script.endswith("audit_tqqq_real_production_readiness.py"):
            root = Path(command[command.index("--out-root") + 1])
            write_json(
                root / session / f"production_readiness_{session}.json",
                {"schema_version": 2, "decision": "NEEDS_EVIDENCE", "summary": {"missing_evidence": 3}},
            )
            return completed(command, 2, {"decision": "NEEDS_EVIDENCE"})
        if script.endswith("summarize_tqqq_real_daily_status.py"):
            root = Path(command[command.index("--out-root") + 1])
            write_json(
                root / session / f"real_daily_status_{session}.json",
                {
                    "schema_version": 2,
                    "decision": status_decision,
                    "next_actions": [f"operator action for {session}", f"bash scripts/run_tqqq_daily_futu_real_trade.sh {session}"],
                },
            )
            return completed(command, 0 if status_decision == "READY_TO_START_REAL_DAILY" else 2, {"decision": status_decision})
        if script.endswith("archive_tqqq_real_daily_evidence_bundle.py"):
            root = Path(command[command.index("--out-root") + 1])
            write_json(root / session / f"real_evidence_bundle_{session}.json", {"schema_version": 2, "decision": "NEEDS_EVIDENCE"})
            return completed(command, 2, {"decision": "NEEDS_EVIDENCE"})
        raise AssertionError(f"unexpected command: {command}")

    return runner


def recording_runner_for(tmp_path: Path, commands: list[list[str]]):
    base = fake_runner_for(tmp_path, readiness_passed=True, launch_ready=True, status_decision="PRE_OPEN_NEEDS_EVIDENCE")

    def runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        commands.append(list(command))
        return base(command)

    return runner


def completed(command: Sequence[str], returncode: int, payload: dict[str, object]) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(list(command), returncode, stdout=json.dumps(payload), stderr="")


def test_real_pretrade_checklist_ready_for_broker_preflight(tmp_path: Path) -> None:
    checklist = build_checklist(
        args_for(tmp_path),
        runner=fake_runner_for(tmp_path, readiness_passed=True, launch_ready=True, status_decision="PRE_OPEN_NEEDS_EVIDENCE"),
    )

    assert checklist["decision"] == "READY_FOR_BROKER_PREFLIGHT"
    assert checklist["passed"] is True
    assert checklist["broker_calls_executed"] is False
    assert any("run_tqqq_futu_real_preflight.sh" in action for action in checklist["next_actions"])
    assert len(checklist["steps"]) == 5


def test_real_pretrade_checklist_broker_preflight_action_sources_launchd_env(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_real_env(args.launchd_env_file)

    checklist = build_checklist(
        args,
        runner=fake_runner_for(tmp_path, readiness_passed=True, launch_ready=True, status_decision="PRE_OPEN_NEEDS_EVIDENCE"),
    )

    assert checklist["decision"] == "READY_FOR_BROKER_PREFLIGHT"
    assert checklist["next_actions"][0] == (
        f"set -a && source {args.launchd_env_file} && set +a && "
        f"bash scripts/run_tqqq_futu_real_preflight.sh {SESSION}"
    )


def test_real_pretrade_checklist_ready_for_real_daily_start(tmp_path: Path) -> None:
    checklist = build_checklist(
        args_for(tmp_path),
        runner=fake_runner_for(tmp_path, readiness_passed=True, launch_ready=True, status_decision="READY_TO_START_REAL_DAILY"),
    )

    assert checklist["decision"] == "READY_FOR_REAL_DAILY_START"
    assert checklist["next_actions"] == [f"bash scripts/run_tqqq_daily_futu_real_trade.sh {SESSION}"]


def test_real_pretrade_checklist_real_daily_start_action_sources_launchd_env(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_real_env(args.launchd_env_file)

    checklist = build_checklist(
        args,
        runner=fake_runner_for(tmp_path, readiness_passed=True, launch_ready=True, status_decision="READY_TO_START_REAL_DAILY"),
    )

    assert checklist["decision"] == "READY_FOR_REAL_DAILY_START"
    assert checklist["next_actions"] == [
        f"set -a && source {args.launchd_env_file} && set +a && bash scripts/run_tqqq_daily_futu_real_trade.sh {SESSION}"
    ]


def test_real_pretrade_checklist_no_go_when_local_gates_fail(tmp_path: Path) -> None:
    checklist = build_checklist(
        args_for(tmp_path),
        runner=fake_runner_for(tmp_path, readiness_passed=False, launch_ready=False, status_decision="PRE_OPEN_NO_GO"),
    )

    assert checklist["decision"] == "PRETRADE_NO_GO"
    assert checklist["passed"] is False
    assert any(item["name"] == "step:real_readiness" for item in checklist["blockers"])
    assert any(item["name"] == "report:status" for item in checklist["blockers"])
    assert any(item["name"] == "report:readiness:failed_check:real_gate_acc_id" for item in checklist["blockers"])
    assert not any("run_tqqq_daily_futu_real_trade.sh" in action for action in checklist["next_actions"])


def test_real_pretrade_checklist_next_actions_bootstrap_missing_launchd_env(tmp_path: Path) -> None:
    args = args_for(tmp_path)

    checklist = build_checklist(
        args,
        runner=fake_runner_for(tmp_path, readiness_passed=False, launch_ready=False, status_decision="PRE_OPEN_NO_GO"),
    )

    assert checklist["launchd_env"]["env_file_state"] == "missing"
    assert checklist["next_actions"][0] == (
        f".venv/bin/python scripts/manage_tqqq_real_launchd_agent.py bootstrap-env --env-file {args.launchd_env_file}"
    )


def test_real_pretrade_checklist_next_actions_name_launchd_env_gate_file(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    args.launchd_env_file.parent.mkdir(parents=True)
    args.launchd_env_file.write_text("export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1\n", encoding="utf-8")
    args.launchd_env_file.chmod(0o600)

    checklist = build_checklist(
        args,
        runner=fake_runner_for(tmp_path, readiness_passed=False, launch_ready=False, status_decision="PRE_OPEN_NO_GO"),
    )

    assert checklist["launchd_env"]["env_file_state"] == "ok"
    assert checklist["launchd_env"]["failed_real_gates"]
    assert checklist["next_actions"][0].startswith(f"Review {args.launchd_env_file} and set required REAL gates:")
    assert checklist["next_actions"][1] == (
        f"Keep NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1 in {args.launchd_env_file} "
        "until REAL preflight and operator status are GO"
    )


def test_real_pretrade_checklist_passes_generated_artifact_paths_to_downstream_reports(tmp_path: Path) -> None:
    commands: list[list[str]] = []
    args = args_for(tmp_path)

    build_checklist(args, runner=recording_runner_for(tmp_path, commands))

    by_script = {Path(command[1]).name: command for command in commands}
    readiness_path = args.readiness_root / SESSION / f"readiness_real_{SESSION}.json"
    preview_path = args.launch_preview_root / SESSION / f"real_launch_preview_{SESSION}.json"
    production_path = args.production_root / SESSION / f"production_readiness_{SESSION}.json"
    status_path = args.status_root / SESSION / f"real_daily_status_{SESSION}.json"
    pretrade_root = args.out_root

    preview_cmd = by_script["preview_tqqq_real_daily_launch.py"]
    assert preview_cmd[preview_cmd.index("--pretrade-root") + 1] == str(pretrade_root)
    assert "--skip-pretrade-checklist-gate" in preview_cmd
    assert preview_cmd[preview_cmd.index("--env-file") + 1] == str(args.launchd_env_file)
    readiness_cmd = by_script["check_tqqq_live_readiness.py"]
    assert readiness_cmd[readiness_cmd.index("--env-file") + 1] == str(args.launchd_env_file)
    production_cmd = by_script["audit_tqqq_real_production_readiness.py"]
    assert production_cmd[production_cmd.index("--readiness-report") + 1] == str(readiness_path)
    assert production_cmd[production_cmd.index("--launchd-agent-dir") + 1] == str(args.launchd_agent_dir)
    assert production_cmd[production_cmd.index("--launchd-env-file") + 1] == str(args.launchd_env_file)

    status_cmd = by_script["summarize_tqqq_real_daily_status.py"]
    assert status_cmd[status_cmd.index("--pretrade-root") + 1] == str(pretrade_root)
    bundle_cmd = by_script["archive_tqqq_real_daily_evidence_bundle.py"]
    assert bundle_cmd[bundle_cmd.index("--readiness-report") + 1] == str(readiness_path)
    assert bundle_cmd[bundle_cmd.index("--launch-preview") + 1] == str(preview_path)
    assert bundle_cmd[bundle_cmd.index("--production-readiness") + 1] == str(production_path)
    assert bundle_cmd[bundle_cmd.index("--operator-status") + 1] == str(status_path)


def test_real_pretrade_checklist_post_write_refresh_indexes_current_checklist(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    checklist = build_checklist(
        args,
        runner=fake_runner_for(tmp_path, readiness_passed=True, launch_ready=True, status_decision="PRE_OPEN_NEEDS_EVIDENCE"),
    )
    checklist_json = args.out_dir / f"real_pretrade_checklist_{SESSION}.json"
    bundle_link_json = args.out_dir / f"real_pretrade_checklist_bundle_link_{SESSION}.json"
    checklist["artifact_paths"]["pretrade_checklist_bundle_link"] = str(bundle_link_json)

    command = post_write_evidence_bundle_command(args, checklist, checklist_json)

    assert command[command.index("--pretrade-checklist") + 1] == str(checklist_json)
    assert command[command.index("--pretrade-checklist-bundle-link") + 1] == str(bundle_link_json)
    assert command[command.index("--readiness-report") + 1] == str(args.readiness_root / SESSION / f"readiness_real_{SESSION}.json")
    assert command[command.index("--launch-preview") + 1] == str(args.launch_preview_root / SESSION / f"real_launch_preview_{SESSION}.json")


def test_real_pretrade_checklist_points_to_bundle_link_without_embedding_hash_result(tmp_path: Path) -> None:
    checklist = {"artifact_paths": {}}
    bundle_link_json = tmp_path / "real_pretrade_checklist_bundle_link.json"
    bundle_link_md = tmp_path / "real_pretrade_checklist_bundle_link.md"

    attach_post_write_bundle_link_pointer(
        checklist,
        bundle_link_json_path=bundle_link_json,
        bundle_link_report_path=bundle_link_md,
    )

    pointer = checklist["post_write_bundle_link"]
    assert pointer["hash_matches_source"] == str(bundle_link_json)
    assert pointer["hash_matches_field"] == "hash_matches"
    assert pointer["checklist_hash_frozen_before_sidecar"] is True
    assert "hash_matches" not in pointer


def test_real_pretrade_checklist_markdown_links_bundle_link_sidecar(tmp_path: Path) -> None:
    checklist = build_checklist(
        args_for(tmp_path),
        runner=fake_runner_for(tmp_path, readiness_passed=True, launch_ready=True, status_decision="PRE_OPEN_NEEDS_EVIDENCE"),
    )
    attach_post_write_bundle_link_pointer(
        checklist,
        bundle_link_json_path=tmp_path / "checklist" / f"real_pretrade_checklist_bundle_link_{SESSION}.json",
        bundle_link_report_path=tmp_path / "checklist" / f"real_pretrade_checklist_bundle_link_{SESSION}.md",
    )

    text = render_markdown(checklist)

    assert "## Bundle Link" in text
    assert "hash_matches_source" in text
    assert "checklist_hash_frozen_before_sidecar" in text
    assert "artifact=`" in text
    assert f"readiness/{SESSION}/readiness_real_{SESSION}.json" in text


def test_real_pretrade_checklist_bundle_link_report_confirms_indexed_hash(tmp_path: Path) -> None:
    checklist_json = tmp_path / "checklist" / f"real_pretrade_checklist_{SESSION}.json"
    checklist_md = checklist_json.with_suffix(".md")
    evidence_path = tmp_path / "evidence" / SESSION / f"real_evidence_bundle_{SESSION}.json"
    write_json(checklist_json, {"schema_version": 1, "decision": "PRETRADE_NO_GO", "session_date": SESSION})
    checklist_md.write_text("# checklist\n", encoding="utf-8")
    write_json(
        evidence_path,
        {
            "schema_version": 2,
            "generated_at_utc": "2026-06-29T14:00:00+00:00",
            "decision": "NO_GO",
            "evidence": {"pretrade_checklist": {"sha256": sha256_file(checklist_json)}},
        },
    )
    checklist = {"session_date": SESSION, "artifact_paths": {"evidence": str(evidence_path)}}
    proc = completed(["python", "scripts/archive_tqqq_real_daily_evidence_bundle.py"], 1, {"decision": "NO_GO"})

    report = build_post_write_bundle_link_report(
        checklist,
        checklist_json_path=checklist_json,
        checklist_report_path=checklist_md,
        proc=proc,
        command=proc.args,
    )

    assert report["hash_matches"] is True
    assert report["checklist_sha256"] == report["indexed_pretrade_checklist_sha256"]
    assert report["evidence_bundle_decision"] == "NO_GO"
    assert report["post_write_evidence_bundle_returncode"] == 1


def test_real_pretrade_checklist_surfaces_launchd_env_gate_summary(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    args.launchd_env_file.parent.mkdir(parents=True)
    args.launchd_env_file.write_text(
        "\n".join(
            [
                "export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=0",
                "export NUGGET_TQQQ_REAL_DAILY_ENABLED=1",
                "export NUGGET_ALLOW_REAL_TRADING=1",
                "export NUGGET_REAL_TRADING_CONFIRMATION=I_ACCEPT_REAL_TQQQ_TRADING",
                "export FUTU_ACC_ID=12345678",
                "",
            ]
        ),
        encoding="utf-8",
    )
    args.launchd_env_file.chmod(0o600)

    checklist = build_checklist(
        args,
        runner=fake_runner_for(tmp_path, readiness_passed=True, launch_ready=True, status_decision="PRE_OPEN_NEEDS_EVIDENCE"),
    )

    assert checklist["decision"] == "READY_FOR_BROKER_PREFLIGHT"
    assert checklist["launchd_env"]["decision"] == "NOT_INSTALLED"
    assert checklist["launchd_env"]["env_ready_for_real_launch"] is True
    assert checklist["launchd_env"]["failed_real_gates"] == []
