from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts.preview_tqqq_real_daily_launch import build_preview


SESSION = "2026-06-29"


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def args_for(tmp_path: Path) -> argparse.Namespace:
    artifact = tmp_path / "artifact.json"
    bundle = tmp_path / "bundle.joblib"
    artifact.write_text('{"profile_key":"p","exit_key":"e"}\n', encoding="utf-8")
    bundle.write_bytes(b"bundle")
    return argparse.Namespace(
        session_date=SESSION,
        out_root=tmp_path / "preview_root",
        out_dir=tmp_path / "preview",
        daily_out_dir=tmp_path / "daily",
        lock_dir=tmp_path / "daily" / ".real_daily_run.lock",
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
        live_deployment_artifact=artifact,
        live_model_bundle=bundle,
        kill_switch_path=tmp_path / "REAL_TRADING_DISABLED.json",
        env_file=None,
        allow_non_today_preview=True,
        allow_active_lock_pid=0,
    )


def ready_env() -> dict[str, str]:
    return {
        "FUTU_ACC_ID": "12345",
        "NUGGET_TQQQ_REAL_DAILY_ENABLED": "1",
        "NUGGET_ALLOW_REAL_TRADING": "1",
        "NUGGET_REAL_TRADING_CONFIRMATION": "I_ACCEPT_REAL_TQQQ_TRADING",
        "MAX_BROKER_SYNC_FAILURES": "3",
    }


def write_real_env(path: Path, *, broker_max_submit_orders: str = "1") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "export NUGGET_TQQQ_REAL_DAILY_ENABLED=1",
                "export NUGGET_ALLOW_REAL_TRADING=1",
                "export NUGGET_REAL_TRADING_CONFIRMATION=I_ACCEPT_REAL_TQQQ_TRADING",
                "export FUTU_ACC_ID=12345",
                "export MAX_BROKER_SYNC_FAILURES=3",
                f"export BROKER_MAX_SUBMIT_ORDERS={broker_max_submit_orders}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_ready_pretrade(args: argparse.Namespace, *, decision: str = "READY_FOR_BROKER_PREFLIGHT") -> None:
    write_json(
        args.pretrade_root / SESSION / f"real_pretrade_checklist_{SESSION}.json",
        {
            "decision": decision,
            "passed": decision in {"READY_FOR_BROKER_PREFLIGHT", "READY_FOR_REAL_DAILY_START", "DAY_COMPLETE"},
            "session_date": SESSION,
            "broker_calls_executed": False,
        },
    )
    write_json(
        args.pretrade_root / SESSION / f"real_pretrade_checklist_bundle_link_{SESSION}.json",
        {"hash_matches": True, "session_date": SESSION},
    )


def test_real_launch_preview_ready_when_gates_paths_and_lock_are_clear(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_ready_pretrade(args)

    preview = build_preview(args, env=ready_env())

    assert preview["decision"] == "READY_TO_LAUNCH"
    assert preview["passed"] is True
    assert preview["completed_markers"] == []
    assert preview["next_actions"] == [f"bash scripts/run_tqqq_daily_futu_real_trade.sh {SESSION}"]


def test_real_launch_preview_blocks_missing_pretrade_checklist(tmp_path: Path) -> None:
    preview = build_preview(args_for(tmp_path), env=ready_env())

    assert preview["decision"] == "NO_GO"
    blockers = {item["name"] for item in preview["blockers"]}
    assert "pretrade_checklist_exists" in blockers
    assert "pretrade_checklist_passed" in blockers
    assert any(f"run_tqqq_real_pretrade_checklist.py --session-date {SESSION}" in action for action in preview["next_actions"])


def test_real_launch_preview_blocks_failed_pretrade_checklist(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_ready_pretrade(args, decision="PRETRADE_NO_GO")

    preview = build_preview(args, env=ready_env())

    assert preview["decision"] == "NO_GO"
    blockers = {item["name"] for item in preview["blockers"]}
    assert "pretrade_checklist_passed" in blockers
    assert "pretrade_checklist_decision" in blockers


def test_real_launch_preview_blocks_pretrade_checklist_that_touched_broker(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_ready_pretrade(args)
    write_json(
        args.pretrade_root / SESSION / f"real_pretrade_checklist_{SESSION}.json",
        {
            "decision": "READY_FOR_BROKER_PREFLIGHT",
            "passed": True,
            "session_date": SESSION,
            "broker_calls_executed": True,
        },
    )

    preview = build_preview(args, env=ready_env())

    assert preview["decision"] == "NO_GO"
    blockers = {item["name"] for item in preview["blockers"]}
    assert "pretrade_checklist_no_broker_calls" in blockers


def test_real_launch_preview_no_go_when_real_gates_are_missing(tmp_path: Path) -> None:
    preview = build_preview(args_for(tmp_path), env={})

    assert preview["decision"] == "NO_GO"
    blockers = {item["name"] for item in preview["blockers"]}
    assert "real_gate_acc_id" in blockers
    assert "real_gate_daily_enabled" in blockers
    assert preview["next_actions"][0].startswith("export FUTU_ACC_ID=...")


def test_real_launch_preview_can_load_real_gates_from_env_file(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_ready_pretrade(args)
    args.env_file = tmp_path / "config" / "tqqq_real_launchd.env"
    write_real_env(args.env_file)

    preview = build_preview(args)

    assert preview["decision"] == "READY_TO_LAUNCH"
    assert preview["config"]["env_source"] == "env_file_overlay"
    assert preview["config"]["env_file_parse_ok"] is True


def test_real_launch_preview_blocks_uncapped_submit_cap_from_env_file(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_ready_pretrade(args)
    args.env_file = tmp_path / "config" / "tqqq_real_launchd.env"
    write_real_env(args.env_file, broker_max_submit_orders="0")

    preview = build_preview(args)

    assert preview["decision"] == "NO_GO"
    blockers = {item["name"] for item in preview["blockers"]}
    assert "broker_max_submit_orders_positive" in blockers


def test_real_launch_preview_blocks_uncapped_entry_submits(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_ready_pretrade(args)
    env = ready_env()
    env["BROKER_MAX_SUBMIT_ORDERS"] = "0"

    preview = build_preview(args, env=env)

    assert preview["decision"] == "NO_GO"
    blockers = {item["name"] for item in preview["blockers"]}
    assert "broker_max_submit_orders_positive" in blockers
    assert "export BROKER_MAX_SUBMIT_ORDERS=1" in preview["next_actions"]


def test_real_launch_preview_blocks_active_kill_switch(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_ready_pretrade(args)
    write_json(args.kill_switch_path, {"reason": "manual pause"})

    preview = build_preview(args, env=ready_env())

    assert preview["decision"] == "NO_GO"
    assert preview["kill_switch"]["decision"] == "KILL_SWITCH_ACTIVE"
    blockers = {item["name"] for item in preview["blockers"]}
    assert "real_kill_switch_clear" in blockers


def test_real_launch_preview_routes_daily_index_only_to_partial_output_guard(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_json(args.daily_out_dir / f"daily_run_index_{SESSION}.json", {"status": "PASS"})

    preview = build_preview(args, env=ready_env())

    assert preview["decision"] == "NO_GO"
    assert preview["completed_markers"] == []
    assert preview["partial_outputs"] == ["daily_index"]
    blockers = {item["name"] for item in preview["blockers"]}
    assert "partial_outputs_guard" in blockers


def test_real_launch_preview_blocks_existing_partial_outputs_without_override(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    (args.daily_out_dir / f"calc_logs_{SESSION}.jsonl").parent.mkdir(parents=True)
    (args.daily_out_dir / f"calc_logs_{SESSION}.jsonl").write_text('{"type":"started"}\n', encoding="utf-8")

    preview = build_preview(args, env=ready_env())

    assert preview["decision"] == "NO_GO"
    assert preview["partial_outputs"] == ["calc_logs"]
    blockers = {item["name"] for item in preview["blockers"]}
    assert "partial_outputs_guard" in blockers


def test_real_launch_preview_ignores_standalone_diagnostic_reports(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_ready_pretrade(args)
    write_json(args.status_root / SESSION / f"real_daily_status_{SESSION}.json", {"decision": "PRE_OPEN_NO_GO"})
    write_json(args.launch_preview_root / SESSION / f"real_launch_preview_{SESSION}.json", {"decision": "NO_GO"})

    preview = build_preview(args, env=ready_env())

    assert preview["decision"] == "READY_TO_LAUNCH"
    assert preview["partial_outputs"] == []
    assert sorted(preview["partial_outputs_guard"]["diagnostic_outputs"]) == [
        "launch_preview_json",
        "pretrade_checklist_bundle_link_json",
        "pretrade_checklist_json",
        "real_daily_status_json",
    ]


def test_real_launch_preview_allows_current_launcher_lock_when_pid_matches(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_ready_pretrade(args)
    pid = os.getpid()
    args.allow_active_lock_pid = pid
    lock_dir = args.lock_dir
    lock_dir.mkdir(parents=True)
    write_json(lock_dir / "metadata.json", {"pid": pid, "session_date": SESSION, "run_log": "runner.log"})

    preview = build_preview(args, env=ready_env())

    assert preview["decision"] == "READY_TO_LAUNCH"
    checks = {item["name"]: item for item in preview["checks"]}
    assert checks["daily_lock_clear"]["status"] == "pass"
    assert "allowed_active_lock_pid=true" in checks["daily_lock_clear"]["detail"]


def test_real_launch_preview_allows_current_launcher_run_log(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    write_ready_pretrade(args)
    run_log = args.daily_out_dir / "logs" / f"real_runner_{SESSION}_20260629T140000Z.log"
    run_log.parent.mkdir(parents=True)
    run_log.write_text("started\n", encoding="utf-8")
    args.current_run_log = run_log

    preview = build_preview(args, env=ready_env())

    assert preview["decision"] == "READY_TO_LAUNCH"
    assert preview["partial_outputs"] == []
    checks = {item["name"]: item for item in preview["checks"]}
    assert checks["partial_outputs_guard"]["status"] == "pass"
