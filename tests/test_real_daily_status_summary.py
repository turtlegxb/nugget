from __future__ import annotations

import argparse
import json
import os
import plistlib
from datetime import UTC, datetime
from pathlib import Path

from scripts.audit_tqqq_real_daily_ops import POST_RUN_HEALTH_REQUIRED_CHECKS, POST_RUN_REQUIRED_FILES, PREFLIGHT_REQUIRED_CHECKS
from scripts.manage_tqqq_real_launchd_agent import build_plist
from scripts.record_tqqq_real_launchd_tick_event import build_event, write_event
from scripts.summarize_tqqq_real_daily_status import build_status, render_markdown


SESSION = "2026-06-29"
SHA = "c" * 64


def ready_real_env() -> dict[str, str]:
    return {
        "FUTU_ACC_ID": "12345",
        "NUGGET_TQQQ_REAL_DAILY_ENABLED": "1",
        "NUGGET_ALLOW_REAL_TRADING": "1",
        "NUGGET_REAL_TRADING_CONFIRMATION": "I_ACCEPT_REAL_TQQQ_TRADING",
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
                f"export BROKER_MAX_SUBMIT_ORDERS={broker_max_submit_orders}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def args_for(tmp_path: Path) -> argparse.Namespace:
    daily_out_dir = tmp_path / "daily"
    return argparse.Namespace(
        session_date=SESSION,
        out_root=tmp_path / "status_root",
        out_dir=tmp_path / "status",
        daily_out_dir=daily_out_dir,
        broker_dir=daily_out_dir / "broker_real",
        readiness_report=tmp_path / "readiness.json",
        preflight_report=tmp_path / "preflight.json",
        health_report=tmp_path / "health.json",
        daily_index=daily_out_dir / f"daily_run_index_{SESSION}.json",
        pre_open_audit=tmp_path / "pre_open_audit.json",
        post_run_audit=tmp_path / "post_run_audit.json",
        lock_dir=daily_out_dir / ".real_daily_run.lock",
        production_out_dir=tmp_path / "production",
        launch_preview_root=tmp_path / "launch_preview",
        readiness_root=tmp_path / "readiness_root",
        pretrade_root=tmp_path / "pretrade_root",
        launch_refusal_root=tmp_path / "launch_refusal_root",
        preflight_root=tmp_path / "preflight_root",
        health_root=tmp_path / "health_root",
        ops_audit_root=tmp_path / "ops_audit_root",
        production_root=tmp_path / "production_root",
        status_root=tmp_path / "status_artifacts",
        evidence_root=tmp_path / "evidence_root",
        kill_switch_path=tmp_path / "REAL_TRADING_DISABLED.json",
        launchd_out_root=tmp_path / "launchd_events",
        launchd_agent_dir=tmp_path / "launchd_agents",
        installed_launchd_agent_dir=tmp_path / "installed_launchd_agents",
        launchd_env_file=tmp_path / "config" / "tqqq_real_launchd.env",
        market_calendar_override_file=tmp_path / "config" / "tqqq_us_market_calendar_overrides.json",
        no_market_calendar_overrides=False,
        allow_non_today_status=False,
        today_et=SESSION,
        allow_active_lock_pid=0,
    )


def write_readiness(tmp_path: Path) -> None:
    write_json(
        tmp_path / "readiness.json",
        {"session_date": SESSION, "mode": "real", "passed": True, "checks": {}},
    )


def write_failed_gate_readiness(tmp_path: Path) -> None:
    write_json(
        tmp_path / "readiness.json",
        {
            "session_date": SESSION,
            "mode": "real",
            "passed": False,
            "checks": {
                "real_gate_acc_id": {"pass": False, "detail": "FUTU_ACC_ID=missing"},
                "real_gate_allow_trading": {"pass": False, "detail": "NUGGET_ALLOW_REAL_TRADING="},
            },
        },
    )


def write_preflight(tmp_path: Path) -> None:
    checks = {name: {"pass": True, "detail": "ok"} for name in PREFLIGHT_REQUIRED_CHECKS}
    write_json(
        tmp_path / "preflight.json",
        {
            "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "session_date": SESSION,
            "passed": True,
            "summary": {"account": {"acc_id": 12345, "security_firm": "FUTUSECURITIES"}},
            "checks": checks,
        },
    )


def write_pretrade_checklist(tmp_path: Path) -> None:
    write_json(
        tmp_path / "pretrade_root" / SESSION / f"real_pretrade_checklist_{SESSION}.json",
        {
            "schema_version": 1,
            "session_date": SESSION,
            "decision": "READY_FOR_BROKER_PREFLIGHT",
            "passed": True,
            "broker_calls_executed": False,
        },
    )


def write_pre_open_audit(tmp_path: Path) -> None:
    write_json(tmp_path / "pre_open_audit.json", {"decision": "GO"})


def write_post_run_audit(tmp_path: Path) -> None:
    write_json(tmp_path / "post_run_audit.json", {"decision": "GO"})


def write_health(tmp_path: Path) -> None:
    checks = {name: {"pass": True, "detail": "ok"} for name in POST_RUN_HEALTH_REQUIRED_CHECKS}
    write_json(
        tmp_path / "health.json",
        {
            "session_date": SESSION,
            "broker_prefix": "futu_real",
            "require_flat": True,
            "passed": True,
            "summary": {"account": {"acc_id": 12345, "security_firm": "FUTUSECURITIES"}},
            "checks": checks,
        },
    )


def write_daily_index(tmp_path: Path) -> None:
    daily_out_dir = tmp_path / "daily"
    files = {
        name: {"exists": True, "size_bytes": 1, "sha256": SHA, "path": str(daily_out_dir / f"{name}.stub")}
        for name in POST_RUN_REQUIRED_FILES
    }
    write_json(
        daily_out_dir / f"daily_run_index_{SESSION}.json",
        {
            "session_date": SESSION,
            "mode": "real",
            "status": "PASS",
            "daily_check_passed": True,
            "failed_checks": [],
            "failed_index_checks": [],
            "index_evidence": {
                "calc_log_summary": {
                    "live_signal_engine_ready_rows": 1,
                    "latest_ready_model_bundle_loaded": True,
                },
                "order_record_summary": {},
            },
            "manifest_mode_matches": True,
            "manifest_date_matches": True,
            "counts": {"calc_log_rows": 2, "broker_sync_event_rows": 1},
            "broker_summary": {
                "trd_env": "REAL",
                "real_preflight": False,
                "real_mutation_enabled": True,
                "account": {"acc_id": 12345, "security_firm": "FUTUSECURITIES"},
            },
            "files": files,
        },
    )


def write_daily_index_with_failed_index_check(tmp_path: Path) -> None:
    write_daily_index(tmp_path)
    path = tmp_path / "daily" / f"daily_run_index_{SESSION}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["failed_index_checks"] = [
        {
            "check": "index_calc_model_bundle_matches_manifest",
            "detail": "calc=/tmp/wrong_model.joblib manifest=/tmp/live_model.joblib",
        }
    ]
    payload["index_evidence"]["calc_log_summary"]["latest_ready_model_bundle_loaded"] = True
    write_json(path, payload)


def test_real_daily_status_ready_to_start_after_pre_open_go(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pre_open_audit(tmp_path)

    status = build_status(args_for(tmp_path), env=ready_real_env())

    assert status["schema_version"] == 2
    assert status["decision"] == "READY_TO_START_REAL_DAILY"
    assert status["severity"] == "ok"
    assert status["component_status"]["pre_open_ops"]["decision"] == "GO"
    assert status["automation"]["current_real_gates"]["decision"] == "CURRENT_REAL_GATES_OK"
    assert status["next_actions"] == [f"bash scripts/run_tqqq_daily_futu_real_trade.sh {SESSION}"]


def test_real_daily_status_blocks_manual_start_when_current_shell_gates_are_missing(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pre_open_audit(tmp_path)

    status = build_status(args_for(tmp_path), env={})

    assert status["decision"] == "CURRENT_REAL_GATES_NOT_SET"
    assert status["severity"] == "blocked"
    assert status["component_status"]["pre_open_ops"]["decision"] == "GO"
    assert status["automation"]["current_real_gates"]["decision"] == "CURRENT_REAL_GATES_NOT_SET"
    assert any(item["name"] == "current_real_gates:real_gate_acc_id" for item in status["blockers"])
    assert status["next_actions"][0].startswith("export FUTU_ACC_ID=...")
    assert f"bash scripts/run_tqqq_daily_futu_real_trade.sh {SESSION}" in status["next_actions"]


def test_real_daily_status_can_use_launchd_env_file_as_manual_start_env(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pre_open_audit(tmp_path)
    args = args_for(tmp_path)
    write_real_env(args.launchd_env_file)

    status = build_status(args, env={})

    assert status["decision"] == "READY_TO_START_REAL_DAILY"
    assert status["automation"]["current_real_gates"]["decision"] == "CURRENT_REAL_GATES_OK"
    assert status["automation"]["current_real_gates"]["source"] == "process_env_plus_env_file"
    assert status["automation"]["current_real_gates"]["env_file_loaded"] is True
    assert status["next_actions"] == [
        f"set -a && source {args.launchd_env_file} && set +a && bash scripts/run_tqqq_daily_futu_real_trade.sh {SESSION}"
    ]


def test_real_daily_status_blocks_uncapped_submit_cap_from_launchd_env_file(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pre_open_audit(tmp_path)
    args = args_for(tmp_path)
    write_real_env(args.launchd_env_file, broker_max_submit_orders="0")

    status = build_status(args, env={})

    assert status["decision"] == "CURRENT_REAL_GATES_NOT_SET"
    assert status["automation"]["current_real_gates"]["source"] == "process_env_plus_env_file"
    assert status["automation"]["current_real_gates"]["broker_max_submit_orders"] == "BROKER_MAX_SUBMIT_ORDERS=0"
    assert any(item["name"] == "current_real_gates:broker_max_submit_orders_positive" for item in status["blockers"])
    assert status["next_actions"][0].startswith(f"Review {args.launchd_env_file} and set required REAL gates:")
    assert "broker_max_submit_orders_positive" in status["next_actions"][0]


def test_real_daily_status_blocks_manual_start_when_entry_submit_cap_is_uncapped(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pre_open_audit(tmp_path)
    env = ready_real_env()
    env["BROKER_MAX_SUBMIT_ORDERS"] = "0"

    status = build_status(args_for(tmp_path), env=env)

    assert status["decision"] == "CURRENT_REAL_GATES_NOT_SET"
    assert status["severity"] == "blocked"
    assert status["automation"]["current_real_gates"]["broker_max_submit_orders"] == "BROKER_MAX_SUBMIT_ORDERS=0"
    assert any(item["name"] == "current_real_gates:broker_max_submit_orders_positive" for item in status["blockers"])
    assert status["next_actions"][0].startswith("export FUTU_ACC_ID=...")
    assert "BROKER_MAX_SUBMIT_ORDERS=1" in status["next_actions"][0]


def test_real_daily_status_reports_lock_before_start_action(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pre_open_audit(tmp_path)
    lock_dir = tmp_path / "daily" / ".real_daily_run.lock"
    lock_dir.mkdir(parents=True)
    write_json(lock_dir / "metadata.json", {"pid": 999999, "session_date": SESSION, "run_log": "runner.log"})

    status = build_status(args_for(tmp_path))

    assert status["decision"] == "LOCK_PRESENT"
    assert status["severity"] == "blocked"
    assert "check_tqqq_real_daily_lock.py" in status["next_actions"][0]


def test_real_daily_status_blocks_start_when_kill_switch_is_active(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pre_open_audit(tmp_path)
    write_json(tmp_path / "REAL_TRADING_DISABLED.json", {"reason": "manual pause"})

    status = build_status(args_for(tmp_path))

    assert status["decision"] == "KILL_SWITCH_ACTIVE"
    assert status["severity"] == "blocked"
    assert status["automation"]["kill_switch"]["active"] is True
    assert "check_tqqq_real_kill_switch.py" in status["next_actions"][0]


def test_real_daily_status_blocks_start_when_session_date_is_not_today_et(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pre_open_audit(tmp_path)
    args = args_for(tmp_path)
    args.today_et = "2026-06-30"

    status = build_status(args)

    assert status["decision"] == "SESSION_DATE_NOT_TODAY"
    assert status["severity"] == "blocked"
    assert status["automation"]["session_clock"]["today_et"] == "2026-06-30"
    assert any(item["name"] == "session_clock:session_date_is_today_et" for item in status["blockers"])
    assert "Use the current New York session date for REAL daily trading: 2026-06-30." in status["next_actions"]


def test_real_daily_status_blocks_start_when_market_is_closed(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pre_open_audit(tmp_path)
    args = args_for(tmp_path)
    write_json(args.market_calendar_override_file, {"closed": {SESSION: "special_closed"}})

    status = build_status(args)

    assert status["decision"] == "MARKET_CLOSED"
    assert status["severity"] == "blocked"
    assert status["automation"]["session_clock"]["closed_reason"] == "special_closed"
    assert any(item["name"] == "session_clock:market_is_trading_session" for item in status["blockers"])
    assert any("US market closed" in action for action in status["next_actions"])


def test_real_daily_status_distinguishes_rendered_and_installed_launchd(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    plist = build_plist(
        label="com.nugget.tqqq.real-daily",
        env_file=args.launchd_env_file,
        log_dir=tmp_path / "launchd_logs",
        interval_seconds=300,
    )
    args.launchd_agent_dir.mkdir(parents=True)
    with (args.launchd_agent_dir / "com.nugget.tqqq.real-daily.plist").open("wb") as handle:
        plistlib.dump(plist, handle)
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pre_open_audit(tmp_path)

    status = build_status(args)

    assert status["automation"]["launchd_rendered_status"]["scope"] == "rendered_artifact"
    assert status["automation"]["launchd_rendered_status"]["decision"] == "RENDERED_OK"
    assert status["automation"]["launchd_rendered_status"]["raw_decision"] == "INSTALLED_OK"
    assert status["automation"]["launchd_installed_status"]["scope"] == "user_launchagent"
    assert status["automation"]["launchd_installed_status"]["decision"] == "NOT_INSTALLED"


def test_real_daily_status_allows_current_launcher_lock_for_final_status(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pretrade_checklist(tmp_path)
    write_pre_open_audit(tmp_path)
    write_daily_index(tmp_path)
    write_health(tmp_path)
    write_post_run_audit(tmp_path)
    lock_dir = tmp_path / "daily" / ".real_daily_run.lock"
    lock_dir.mkdir(parents=True)
    pid = os.getpid()
    write_json(lock_dir / "metadata.json", {"pid": pid, "session_date": SESSION, "run_log": "runner.log"})
    args = args_for(tmp_path)
    args.allow_active_lock_pid = pid

    status = build_status(args)

    assert status["decision"] == "DAY_COMPLETE"
    assert status["component_status"]["lock"]["decision"] == "SELF_LOCK_ALLOWED"


def test_real_daily_status_expands_real_gate_next_actions(tmp_path: Path) -> None:
    write_failed_gate_readiness(tmp_path)

    status = build_status(args_for(tmp_path))

    assert status["decision"] == "PRE_OPEN_NO_GO"
    assert status["summary"]["components_with_blockers"] > 0
    assert status["summary"]["components_with_missing_evidence"] > 0
    assert status["summary"]["blocker_count"] == len(status["blockers"])
    assert status["summary"]["missing_evidence_count"] == len(status["missing_evidence"])
    assert any(item["name"] == "pre_open_ops:readiness_passed" for item in status["blockers"])
    assert any(item["name"] == "pre_open_ops:preflight_report_exists" for item in status["missing_evidence"])
    assert status["next_actions"][0].startswith("export FUTU_ACC_ID=...")
    assert all("${SESSION_DATE}" not in action for action in status["next_actions"])
    assert any(SESSION in action for action in status["next_actions"])


def test_real_daily_status_rewrites_recovery_actions_with_launchd_env_file(tmp_path: Path) -> None:
    write_failed_gate_readiness(tmp_path)
    args = args_for(tmp_path)
    write_real_env(args.launchd_env_file)

    status = build_status(args, env={})

    assert status["decision"] == "PRE_OPEN_NO_GO"
    assert status["automation"]["current_real_gates"]["decision"] == "CURRENT_REAL_GATES_OK"
    assert not any(action.startswith("export FUTU_ACC_ID=...") for action in status["next_actions"])
    assert any(
        action
        == (
            f".venv/bin/python scripts/check_tqqq_live_readiness.py --mode real --session-date {SESSION} "
            f"--env-file {args.launchd_env_file}"
        )
        for action in status["next_actions"]
    )
    assert any(
        action
        == (
            f"set -a && source {args.launchd_env_file} && set +a && "
            f"bash scripts/run_tqqq_futu_real_preflight.sh {SESSION}"
        )
        for action in status["next_actions"]
    )


def test_real_daily_status_treats_standalone_status_report_as_diagnostic(tmp_path: Path) -> None:
    write_failed_gate_readiness(tmp_path)
    args = args_for(tmp_path)
    stale_status = args.status_root / SESSION / f"real_daily_status_{SESSION}.json"
    write_json(stale_status, {"decision": "PRE_OPEN_NO_GO"})

    status = build_status(args)

    assert status["decision"] == "PRE_OPEN_NO_GO"
    assert status["automation"]["partial_outputs_guard"]["decision"] == "CLEAR"
    assert status["automation"]["partial_outputs_guard"]["existing_outputs"] == []
    assert status["automation"]["partial_outputs_guard"]["diagnostic_outputs"] == ["real_daily_status_json"]
    assert status["component_status"]["partial_outputs_guard"]["decision"] == "CLEAR"
    assert not any(item["name"] == "partial_outputs_guard:partial_outputs_guard" for item in status["blockers"])
    assert not any("NUGGET_TQQQ_REAL_PARTIAL_RERUN_ALLOWED" in action for action in status["next_actions"])


def test_real_daily_status_summarizes_diagnostic_refusal_reason(tmp_path: Path) -> None:
    write_failed_gate_readiness(tmp_path)
    args = args_for(tmp_path)
    refusal = args.launch_refusal_root / SESSION / f"real_daily_launch_refusal_{SESSION}.json"
    write_json(
        refusal,
        {
            "passed": False,
            "mode": "real",
            "session_date": SESSION,
            "refusal": {
                "broker_calls_executed": False,
                "kind": "daily_launch",
                "reason_code": "missing_real_daily_enabled_gate",
            },
        },
    )

    status = build_status(args)

    assert status["automation"]["partial_outputs_guard"]["diagnostic_refusals"] == [
        {
            "broker_calls_executed": False,
            "kind": "daily_launch",
            "name": "daily_launch_refusal_json",
            "path": str(refusal),
            "reason_code": "missing_real_daily_enabled_gate",
        }
    ]
    markdown = render_markdown(status)
    assert "## Diagnostic Refusals" in markdown
    assert "daily_launch_refusal_json" in markdown
    assert "reason_code=`missing_real_daily_enabled_gate`" in markdown
    assert "broker_calls_executed=`False`" in markdown


def test_real_daily_status_surfaces_partial_outputs_recovery_actions(tmp_path: Path) -> None:
    write_failed_gate_readiness(tmp_path)
    args = args_for(tmp_path)
    calc_logs = args.daily_out_dir / f"calc_logs_{SESSION}.jsonl"
    calc_logs.parent.mkdir(parents=True)
    calc_logs.write_text('{"type":"started"}\n', encoding="utf-8")
    write_json(args.status_root / SESSION / f"real_daily_status_{SESSION}.json", {"decision": "PRE_OPEN_NO_GO"})

    status = build_status(args)

    assert status["decision"] == "PRE_OPEN_NO_GO"
    assert status["automation"]["partial_outputs_guard"]["decision"] == "PARTIAL_OUTPUTS_EXIST"
    assert status["automation"]["partial_outputs_guard"]["existing_outputs"] == ["calc_logs"]
    assert status["automation"]["partial_outputs_guard"]["diagnostic_outputs"] == ["real_daily_status_json"]
    assert status["component_status"]["partial_outputs_guard"]["decision"] == "PARTIAL_OUTPUTS_EXIST"
    assert any(item["name"] == "partial_outputs_guard:partial_outputs_guard" for item in status["blockers"])
    assert any("check_tqqq_real_partial_outputs_guard.py" in action for action in status["next_actions"])
    assert "export NUGGET_TQQQ_REAL_PARTIAL_RERUN_ALLOWED=1" in status["next_actions"]
    assert f"bash scripts/run_tqqq_daily_futu_real_trade.sh {SESSION}" in status["next_actions"]


def test_real_daily_status_surfaces_launchd_tick_exit_nonzero(tmp_path: Path) -> None:
    args = args_for(tmp_path)
    event = build_event(
        argparse.Namespace(
            session_date=SESSION,
            out_root=args.launchd_out_root,
            event="real_daily_runner_finished",
            decision="EXIT_NONZERO",
            detail="session=2026-06-29 exit_status=2",
            exit_status=2,
            env_file=args.launchd_env_file,
            kill_switch_path=args.kill_switch_path,
            ny_time="0930",
            launch_window="0920-0935",
            extra_json="",
        )
    )
    write_event(event, args.launchd_out_root, SESSION)

    status = build_status(args)

    assert status["automation"]["launchd_tick_events"]["decision"] == "ATTENTION_REQUIRED"
    assert "latest_not_error" in status["automation"]["launchd_tick_events"]["failed_checks"]
    assert any(item["name"] == "launchd_tick_events:latest_not_error" for item in status["blockers"])


def test_real_daily_status_surfaces_daily_index_failed_index_checks(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pretrade_checklist(tmp_path)
    write_pre_open_audit(tmp_path)
    write_daily_index_with_failed_index_check(tmp_path)
    write_health(tmp_path)
    write_post_run_audit(tmp_path)

    status = build_status(args_for(tmp_path))

    assert status["decision"] == "POST_RUN_NO_GO"
    assert status["automation"]["daily_index"]["decision"] == "FAIL"
    assert status["automation"]["daily_index"]["failed_index_checks"] == ["index_calc_model_bundle_matches_manifest"]
    assert any(
        item["name"] == "daily_index:failed_index_check:index_calc_model_bundle_matches_manifest"
        for item in status["blockers"]
    )
    assert any("daily_run_index_2026-06-29.md" in action for action in status["next_actions"])
    markdown = render_markdown(status)
    assert "daily_index: `FAIL`" in markdown
    assert "failed_index_check_count=`1`" in markdown


def test_real_daily_status_day_complete_when_all_evidence_is_ready(tmp_path: Path) -> None:
    write_readiness(tmp_path)
    write_preflight(tmp_path)
    write_pretrade_checklist(tmp_path)
    write_pre_open_audit(tmp_path)
    write_daily_index(tmp_path)
    write_health(tmp_path)
    write_post_run_audit(tmp_path)

    status = build_status(args_for(tmp_path))

    assert status["decision"] == "DAY_COMPLETE"
    assert status["passed"] is True
    assert status["summary"]["components"] == 12
    assert status["summary"]["components_with_blockers"] == 0
    assert status["summary"]["components_with_missing_evidence"] == 0
    assert status["summary"]["blocker_count"] == 0
    assert status["summary"]["missing_evidence_count"] == 0
    assert status["blockers"] == []
    assert status["missing_evidence"] == []
    assert status["component_status"]["post_run_ops"]["decision"] == "GO"
    assert status["component_status"]["partial_outputs_guard"]["decision"] == "NOT_APPLICABLE_AFTER_DAY_COMPLETE"
    assert status["component_status"]["production_readiness"]["decision"] == "READY_FOR_REAL_DAILY"
    assert status["automation"]["kill_switch"]["decision"] == "CLEAR"
    assert status["automation"]["launchd_rendered_status"]["decision"] == "NOT_INSTALLED"
    assert status["automation"]["launchd_installed_status"]["decision"] == "NOT_INSTALLED"
    assert status["automation"]["launchd_tick_events"]["decision"] == "PASS"
    assert status["automation"]["launchd_tick_events"]["event_count"] == 0
    assert status["automation"]["daily_index"]["decision"] == "PASS"
