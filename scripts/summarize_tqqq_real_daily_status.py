#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.audit_tqqq_real_daily_ops import build_audit as build_ops_audit
from scripts.audit_tqqq_real_production_readiness import build_audit as build_production_audit
from scripts.check_tqqq_real_daily_lock import build_check as build_lock_check
from scripts.check_tqqq_real_kill_switch import DEFAULT_KILL_SWITCH_PATH, build_check as build_kill_switch_check
from scripts.check_tqqq_real_launchd_status import build_status as build_launchd_status
from scripts.check_tqqq_real_launchd_status import read_env_assignments
from scripts.check_tqqq_real_launchd_tick_events import build_check as build_launchd_tick_check
from scripts.check_tqqq_real_partial_outputs_guard import build_guard as build_partial_outputs_guard
from scripts.check_tqqq_us_market_session import (
    DEFAULT_OVERRIDE_FILE as DEFAULT_MARKET_CALENDAR_OVERRIDE_FILE,
    build_report as build_market_session_report,
    parse_date as parse_market_session_date,
)

NY_TZ = ZoneInfo("America/New_York")
DEFAULT_STATUS_ROOT = ROOT_DIR / "data/live/tqqq_real_daily_status"
DEFAULT_DAILY_ROOT = ROOT_DIR / "data/live/tqqq_futu_real_trade"
DEFAULT_READINESS_ROOT = ROOT_DIR / "data/live/tqqq_readiness"
DEFAULT_PREFLIGHT_ROOT = ROOT_DIR / "data/live/tqqq_real_preflight"
DEFAULT_HEALTH_ROOT = ROOT_DIR / "data/live/tqqq_real_health_snapshot"
DEFAULT_OPS_AUDIT_ROOT = ROOT_DIR / "data/live/tqqq_real_ops_audit"
DEFAULT_PRODUCTION_ROOT = ROOT_DIR / "data/live/tqqq_real_production_readiness"
DEFAULT_PRETRADE_ROOT = ROOT_DIR / "data/live/tqqq_real_pretrade_checklist"
DEFAULT_LAUNCH_REFUSAL_ROOT = ROOT_DIR / "data/live/tqqq_real_launch_refusal"
DEFAULT_LAUNCHD_OUT_ROOT = ROOT_DIR / "data/live/tqqq_launchd"
DEFAULT_LAUNCHD_AGENT_DIR = ROOT_DIR / "data/live/tqqq_launchd"
DEFAULT_INSTALLED_LAUNCHD_AGENT_DIR = Path.home() / "Library/LaunchAgents"
DEFAULT_LAUNCHD_ENV_FILE = ROOT_DIR / "config/tqqq_real_launchd.env"
DEFAULT_LAUNCHD_LABEL = "com.nugget.tqqq.real-daily"
REAL_CONFIRMATION_PHRASE = "I_ACCEPT_REAL_TQQQ_TRADING"
REPORT_SCHEMA_VERSION = 2

OK_DECISIONS = {"READY_TO_START_REAL_DAILY", "DAY_COMPLETE"}
ATTENTION_DECISIONS = {
    "PRE_OPEN_NEEDS_EVIDENCE",
    "READY_TO_START_AFTER_PRE_OPEN_AUDIT_ARCHIVE",
    "POST_RUN_NEEDS_EVIDENCE",
    "RUN_COMPLETE_PRODUCTION_EVIDENCE_INCOMPLETE",
    "ACTION_REQUIRED",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only operator status for one TQQQ REAL daily trading session."
    )
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_STATUS_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--daily-out-dir", type=Path)
    parser.add_argument("--broker-dir", type=Path)
    parser.add_argument("--readiness-report", type=Path)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--health-report", type=Path)
    parser.add_argument("--daily-index", type=Path)
    parser.add_argument("--pre-open-audit", type=Path)
    parser.add_argument("--post-run-audit", type=Path)
    parser.add_argument("--lock-dir", type=Path)
    parser.add_argument("--production-out-dir", type=Path)
    parser.add_argument("--launch-preview-root", type=Path)
    parser.add_argument("--readiness-root", type=Path)
    parser.add_argument("--pretrade-root", type=Path)
    parser.add_argument("--launch-refusal-root", type=Path)
    parser.add_argument("--preflight-root", type=Path)
    parser.add_argument("--health-root", type=Path)
    parser.add_argument("--ops-audit-root", type=Path)
    parser.add_argument("--production-root", type=Path)
    parser.add_argument("--status-root", type=Path)
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--kill-switch-path", type=Path, default=DEFAULT_KILL_SWITCH_PATH)
    parser.add_argument("--launchd-out-root", type=Path, default=DEFAULT_LAUNCHD_OUT_ROOT)
    parser.add_argument("--launchd-agent-dir", type=Path, default=DEFAULT_LAUNCHD_AGENT_DIR)
    parser.add_argument("--installed-launchd-agent-dir", type=Path, default=DEFAULT_INSTALLED_LAUNCHD_AGENT_DIR)
    parser.add_argument("--launchd-env-file", type=Path, default=DEFAULT_LAUNCHD_ENV_FILE)
    parser.add_argument("--market-calendar-override-file", type=Path, default=DEFAULT_MARKET_CALENDAR_OVERRIDE_FILE)
    parser.add_argument("--no-market-calendar-overrides", action="store_true")
    parser.add_argument("--allow-non-today-status", action="store_true")
    parser.add_argument("--today-et")
    parser.add_argument("--allow-active-lock-pid", type=int, default=0)
    return parser.parse_args()


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def read_json_report(path: Path) -> tuple[dict[str, Any], str]:
    if not path.exists():
        return {}, "missing"
    if path.stat().st_size == 0:
        return {}, "empty"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, f"unreadable: {exc}"
    if not isinstance(value, dict):
        return {}, "not_json_object"
    return value, "ok"


def build_status(args: argparse.Namespace, env: dict[str, str] | None = None) -> dict[str, Any]:
    env = {str(key): str(value) for key, value in (os.environ if env is None else env).items()}
    session_date = str(args.session_date)
    out_dir = resolve(args.out_dir, Path(args.out_root) / session_date)
    daily_out_dir = resolve(args.daily_out_dir, DEFAULT_DAILY_ROOT / session_date)
    broker_dir = resolve(args.broker_dir, daily_out_dir / "broker_real")
    readiness_report = resolve(
        args.readiness_report,
        DEFAULT_READINESS_ROOT / session_date / f"readiness_real_{session_date}.json",
    )
    preflight_report = resolve_preflight_report(args.preflight_report, session_date, broker_dir)
    health_report = resolve(
        args.health_report,
        DEFAULT_HEALTH_ROOT / session_date / f"futu_real_broker_health_check_{session_date}.json",
    )
    daily_index = resolve(args.daily_index, daily_out_dir / f"daily_run_index_{session_date}.json")
    pre_open_audit = resolve(
        args.pre_open_audit,
        DEFAULT_OPS_AUDIT_ROOT / session_date / f"real_ops_audit_pre_open_{session_date}.json",
    )
    post_run_audit = resolve(
        args.post_run_audit,
        DEFAULT_OPS_AUDIT_ROOT / session_date / f"real_ops_audit_post_run_{session_date}.json",
    )
    lock_dir = resolve(args.lock_dir, daily_out_dir / ".real_daily_run.lock")
    production_out_dir = resolve(args.production_out_dir, DEFAULT_PRODUCTION_ROOT / session_date)
    launch_preview_root = resolve(getattr(args, "launch_preview_root", None), ROOT_DIR / "data/live/tqqq_real_launch_preview")
    readiness_root = resolve(getattr(args, "readiness_root", None), DEFAULT_READINESS_ROOT)
    pretrade_root = resolve(getattr(args, "pretrade_root", None), DEFAULT_PRETRADE_ROOT)
    launch_refusal_root = resolve(getattr(args, "launch_refusal_root", None), DEFAULT_LAUNCH_REFUSAL_ROOT)
    preflight_root = resolve(getattr(args, "preflight_root", None), DEFAULT_PREFLIGHT_ROOT)
    health_root = resolve(getattr(args, "health_root", None), DEFAULT_HEALTH_ROOT)
    ops_audit_root = resolve(getattr(args, "ops_audit_root", None), DEFAULT_OPS_AUDIT_ROOT)
    production_root = resolve(getattr(args, "production_root", None), production_out_dir.parent)
    status_root = resolve(getattr(args, "status_root", None), DEFAULT_STATUS_ROOT)
    evidence_root = resolve(getattr(args, "evidence_root", None), ROOT_DIR / "data/live/tqqq_real_evidence_bundle")
    kill_switch_path = resolve(getattr(args, "kill_switch_path", None), DEFAULT_KILL_SWITCH_PATH)
    launchd_out_root = resolve(getattr(args, "launchd_out_root", None), DEFAULT_LAUNCHD_OUT_ROOT)
    launchd_agent_dir = resolve(getattr(args, "launchd_agent_dir", None), DEFAULT_LAUNCHD_AGENT_DIR)
    installed_launchd_agent_dir = resolve(
        getattr(args, "installed_launchd_agent_dir", None),
        DEFAULT_INSTALLED_LAUNCHD_AGENT_DIR,
    )
    launchd_env_file = resolve(getattr(args, "launchd_env_file", None), DEFAULT_LAUNCHD_ENV_FILE)
    market_calendar_override_file = resolve(
        getattr(args, "market_calendar_override_file", None),
        DEFAULT_MARKET_CALENDAR_OVERRIDE_FILE,
    )
    daily_index_report, daily_index_state = read_json_report(daily_index)

    session_clock = build_session_clock(
        session_date,
        today_et=str(getattr(args, "today_et", "") or datetime.now(NY_TZ).date().isoformat()),
        allow_non_today_status=bool(getattr(args, "allow_non_today_status", False)),
        override_file=None if bool(getattr(args, "no_market_calendar_overrides", False)) else market_calendar_override_file,
    )
    launch_env, launch_env_source = build_launch_env(env, launchd_env_file)
    current_real_gates = build_current_real_gates(launch_env, env_source=launch_env_source)
    lock = build_lock_check(
        argparse.Namespace(
            session_date=session_date,
            out_root=daily_out_dir.parent,
            out_dir=daily_out_dir,
            lock_dir=lock_dir,
        )
    )
    lock_for_decision = normalize_allowed_self_lock(lock, int(args.allow_active_lock_pid or 0))
    kill_switch = build_kill_switch_check(kill_switch_path)
    launchd_status = build_launchd_status(
        argparse.Namespace(
            label=DEFAULT_LAUNCHD_LABEL,
            agent_dir=launchd_agent_dir,
            env_file=launchd_env_file,
            expected_interval_seconds=300,
            require_installed=False,
            require_env_file=False,
            require_loaded=False,
            skip_launchctl=True,
        )
    )
    installed_launchd_probe = build_launchd_status(
        argparse.Namespace(
            label=DEFAULT_LAUNCHD_LABEL,
            agent_dir=installed_launchd_agent_dir,
            env_file=launchd_env_file,
            expected_interval_seconds=300,
            require_installed=False,
            require_env_file=False,
            require_loaded=False,
            skip_launchctl=True,
        )
    )
    installed_launchd_status = build_launchd_status(
        argparse.Namespace(
            label=DEFAULT_LAUNCHD_LABEL,
            agent_dir=installed_launchd_agent_dir,
            env_file=launchd_env_file,
            expected_interval_seconds=300,
            require_installed=False,
            require_env_file=str(installed_launchd_probe.get("plist_state", "")) != "missing",
            require_loaded=False,
            skip_launchctl=True,
        )
    )
    launchd_tick_events = build_launchd_tick_check(
        argparse.Namespace(
            session_date=session_date,
            out_root=launchd_out_root,
            events_jsonl=None,
            latest_json=None,
            require_event=False,
            allow_refuse=False,
        )
    )
    partial_outputs_guard = build_partial_outputs_guard(
        argparse.Namespace(
            session_date=session_date,
            daily_out_dir=daily_out_dir,
            launch_preview_root=launch_preview_root,
            readiness_root=readiness_root,
            pretrade_root=pretrade_root,
            launch_refusal_root=launch_refusal_root,
            preflight_root=preflight_root,
            health_root=health_root,
            ops_audit_root=ops_audit_root,
            production_root=production_root,
            status_root=status_root,
            evidence_root=evidence_root,
            current_run_log=None,
            allow_partial_rerun=False,
        )
    )
    pre_open = build_ops_audit(
        argparse.Namespace(
            session_date=session_date,
            phase="pre_open",
            daily_out_dir=daily_out_dir,
            broker_dir=broker_dir,
            readiness_report=readiness_report,
            preflight_report=preflight_report,
            daily_index=daily_index,
            health_report=health_report,
            audit_out_dir=DEFAULT_OPS_AUDIT_ROOT / session_date,
            max_preflight_age_minutes=60,
        )
    )
    post_run = build_ops_audit(
        argparse.Namespace(
            session_date=session_date,
            phase="post_run",
            daily_out_dir=daily_out_dir,
            broker_dir=broker_dir,
            readiness_report=readiness_report,
            preflight_report=preflight_report,
            daily_index=daily_index,
            health_report=health_report,
            audit_out_dir=DEFAULT_OPS_AUDIT_ROOT / session_date,
            max_preflight_age_minutes=60,
        )
    )
    production = build_production_audit(
        argparse.Namespace(
            session_date=session_date,
            out_root=DEFAULT_PRODUCTION_ROOT,
            out_dir=production_out_dir,
            readiness_report=readiness_report,
            pretrade_checklist=pretrade_root / session_date / f"real_pretrade_checklist_{session_date}.json",
            preflight_report=preflight_report,
            health_report=health_report,
            pre_open_audit=pre_open_audit,
            post_run_audit=post_run_audit,
            daily_index=daily_index,
            lock_dir=lock_dir,
            kill_switch_path=kill_switch_path,
            launchd_out_root=launchd_out_root,
            launchd_agent_dir=launchd_agent_dir,
            launchd_env_file=launchd_env_file,
            allow_active_lock_pid=int(args.allow_active_lock_pid or 0),
        )
    )

    decision = choose_decision(
        lock_for_decision,
        kill_switch,
        session_clock,
        current_real_gates,
        pre_open,
        post_run,
        production,
        daily_index,
        pre_open_audit,
    )
    severity = decision_severity(decision)
    actions = next_actions(
        decision,
        pre_open,
        post_run,
        production,
        daily_index_report,
        daily_index_state,
        daily_index,
        kill_switch,
        partial_outputs_guard,
        session_clock,
        current_real_gates,
        session_date,
    )
    partial_guard_is_terminal_noise = decision == "DAY_COMPLETE"
    manual_start_gate_required = not daily_index.exists() and pre_open.get("decision") == "GO"
    suppress_session_clock_blockers = decision in {
        "DAY_COMPLETE",
        "RUN_COMPLETE_PRODUCTION_EVIDENCE_INCOMPLETE",
        "POST_RUN_NEEDS_EVIDENCE",
        "POST_RUN_NO_GO",
    }
    component_status = {
        "session_clock": session_clock_component_summary(
            session_clock,
            suppress_blockers=suppress_session_clock_blockers,
        ),
        "current_real_gates": current_real_gates_component_summary(
            current_real_gates,
            suppress_blockers=not manual_start_gate_required,
        ),
        "lock": component_summary(lock_for_decision, decision_key="decision"),
        "kill_switch": component_summary(kill_switch, decision_key="decision"),
        "launchd_rendered_status": component_summary(launchd_status, decision_key="decision"),
        "launchd_installed_status": component_summary(installed_launchd_status, decision_key="decision"),
        "launchd_tick_events": component_summary(launchd_tick_events, decision_key="decision"),
        "partial_outputs_guard": partial_outputs_component_summary(
            partial_outputs_guard,
            suppress_blockers=partial_guard_is_terminal_noise,
        ),
        "daily_index": daily_index_component_summary(
            daily_index_report,
            state=daily_index_state,
            path=daily_index,
            suppress_missing=not daily_index.exists(),
        ),
        "pre_open_ops": component_summary(pre_open, decision_key="decision"),
        "post_run_ops": component_summary(post_run, decision_key="decision"),
        "production_readiness": component_summary(production, decision_key="decision"),
    }
    aggregate = aggregate_component_status(component_status)

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "decision": decision,
        "severity": severity,
        "passed": decision == "DAY_COMPLETE",
        "out_dir": str(out_dir),
        "summary": {
            "components": int(len(component_status)),
            "components_with_blockers": int(len(aggregate["components_with_blockers"])),
            "components_with_missing_evidence": int(len(aggregate["components_with_missing_evidence"])),
            "blocker_count": int(len(aggregate["blockers"])),
            "missing_evidence_count": int(len(aggregate["missing_evidence"])),
            "next_action_count": int(len(actions)),
        },
        "blockers": aggregate["blockers"],
        "missing_evidence": aggregate["missing_evidence"],
        "evidence": {
            "daily_out_dir": file_brief(daily_out_dir),
            "broker_dir": file_brief(broker_dir),
            "readiness_report": file_brief(readiness_report),
            "preflight_report": file_brief(preflight_report),
            "pre_open_audit": file_brief(pre_open_audit),
            "daily_index": file_brief(daily_index),
            "health_report": file_brief(health_report),
            "post_run_audit": file_brief(post_run_audit),
            "lock_dir": file_brief(lock_dir),
            "production_out_dir": file_brief(production_out_dir),
            "kill_switch": file_brief(kill_switch_path),
            "market_calendar_override_file": file_brief(market_calendar_override_file),
            "launchd_plist": file_brief(Path(str(launchd_status.get("plist_path", "")))),
            "launchd_installed_plist": file_brief(Path(str(installed_launchd_status.get("plist_path", "")))),
            "launchd_tick_events": file_brief(Path(str(launchd_tick_events.get("events_jsonl", "")))),
            "launchd_tick_latest": file_brief(Path(str(launchd_tick_events.get("latest_json", "")))),
        },
        "automation": {
            "session_clock": session_clock_summary(session_clock),
            "current_real_gates": current_real_gates_summary(current_real_gates),
            "kill_switch": kill_switch_summary(kill_switch),
            "launchd_status": launchd_status_summary(launchd_status, scope="rendered_artifact"),
            "launchd_rendered_status": launchd_status_summary(launchd_status, scope="rendered_artifact"),
            "launchd_installed_status": launchd_status_summary(installed_launchd_status, scope="user_launchagent"),
            "launchd_tick_events": launchd_tick_summary(launchd_tick_events),
            "partial_outputs_guard": partial_outputs_summary(partial_outputs_guard),
            "daily_index": daily_index_summary(daily_index_report, daily_index_state, daily_index),
        },
        "component_status": component_status,
        "next_actions": actions,
        "details": {
            "lock": lock_for_decision,
            "kill_switch": kill_switch,
            "launchd_rendered_status": launchd_status,
            "launchd_installed_status": installed_launchd_status,
            "launchd_tick_events": launchd_tick_events,
            "partial_outputs_guard": partial_outputs_guard,
            "daily_index": {
                "state": daily_index_state,
                "report": daily_index_report,
                "path": str(daily_index),
            },
            "session_clock": session_clock,
            "current_real_gates": current_real_gates,
            "pre_open_ops": pre_open,
            "post_run_ops": post_run,
            "production_readiness": production,
        },
    }


def resolve_preflight_report(path: Path | None, session_date: str, broker_dir: Path) -> Path:
    if path is not None:
        return resolve(path, path)
    canonical = DEFAULT_PREFLIGHT_ROOT / session_date / f"real_preflight_check_{session_date}.json"
    broker = broker_dir / f"real_preflight_check_{session_date}.json"
    if not canonical.exists() and broker.exists():
        return broker
    return canonical


def build_session_clock(
    session_date: str,
    *,
    today_et: str,
    allow_non_today_status: bool,
    override_file: Path | None,
) -> dict[str, Any]:
    market_session: dict[str, Any]
    try:
        market_session = build_market_session_report(
            parse_market_session_date(session_date),
            override_file=override_file,
        )
    except Exception as exc:
        market_session = {
            "session_date": session_date,
            "timezone": "America/New_York",
            "calendar_error": f"invalid_session_date: {exc}",
            "is_trading_session": False,
            "closed_reason": "",
            "override_file": str(override_file or ""),
        }
    checks = {
        "session_date_is_today_et": {
            "pass": bool(allow_non_today_status or session_date == today_et),
            "detail": f"session_date={session_date} today_et={today_et} allow_non_today_status={allow_non_today_status}",
        },
        "market_calendar_ok": {
            "pass": not bool(market_session.get("calendar_error")),
            "detail": str(market_session.get("calendar_error", "") or "ok"),
        },
        "market_is_trading_session": {
            "pass": bool(market_session.get("is_trading_session")),
            "detail": str(market_session.get("closed_reason", "") or "open"),
        },
    }
    if not checks["market_calendar_ok"]["pass"]:
        decision = "MARKET_CALENDAR_ERROR"
    elif not checks["session_date_is_today_et"]["pass"]:
        decision = "SESSION_DATE_NOT_TODAY"
    elif not checks["market_is_trading_session"]["pass"]:
        decision = "MARKET_CLOSED"
    else:
        decision = "SESSION_OK"
    return {
        "decision": decision,
        "passed": decision == "SESSION_OK",
        "session_date": session_date,
        "today_et": today_et,
        "allow_non_today_status": allow_non_today_status,
        "market_session": market_session,
        "checks": checks,
    }


def build_launch_env(env: dict[str, str], env_file: Path) -> tuple[dict[str, str], dict[str, Any]]:
    effective = dict(env)
    source: dict[str, Any] = {
        "source": "process_env",
        "env_file": str(env_file),
        "env_file_exists": env_file.exists(),
        "env_file_loaded": False,
        "env_file_parse_ok": None,
        "env_file_parse_warning_count": 0,
        "env_file_parse_warnings": [],
        "env_file_read_error": "",
        "keys_loaded": [],
    }
    if not env_file.exists():
        return effective, source

    values, warnings, read_error = read_env_assignments(env_file)
    source.update(
        {
            "source": "process_env_plus_env_file",
            "env_file_loaded": read_error == "",
            "env_file_parse_ok": read_error == "",
            "env_file_parse_warning_count": len(warnings),
            "env_file_parse_warnings": warnings,
            "env_file_read_error": read_error,
            "keys_loaded": sorted(values),
        }
    )
    if read_error == "":
        effective.update(values)
    return effective, source


def build_current_real_gates(env: dict[str, str], *, env_source: dict[str, Any] | None = None) -> dict[str, Any]:
    env_source = env_source or {"source": "process_env"}
    acc_id = str(env.get("FUTU_ACC_ID", "") or "")
    submit_cap = str(env.get("BROKER_MAX_SUBMIT_ORDERS", "1") or "")
    checks = {
        "real_gate_daily_enabled": {
            "pass": env.get("NUGGET_TQQQ_REAL_DAILY_ENABLED") == "1",
            "detail": "set" if env.get("NUGGET_TQQQ_REAL_DAILY_ENABLED") == "1" else "missing_or_not_1",
        },
        "real_gate_allow_trading": {
            "pass": env.get("NUGGET_ALLOW_REAL_TRADING") == "1",
            "detail": "set" if env.get("NUGGET_ALLOW_REAL_TRADING") == "1" else "missing_or_not_1",
        },
        "real_gate_confirmation": {
            "pass": env.get("NUGGET_REAL_TRADING_CONFIRMATION") == REAL_CONFIRMATION_PHRASE,
            "detail": "set" if env.get("NUGGET_REAL_TRADING_CONFIRMATION") == REAL_CONFIRMATION_PHRASE else "missing_or_mismatch",
        },
        "real_gate_acc_id": {
            "pass": bool(acc_id and acc_id != "0"),
            "detail": "set" if acc_id and acc_id != "0" else "missing_or_zero",
        },
        "broker_max_submit_orders_positive": {
            "pass": is_positive_integer(submit_cap),
            "detail": f"BROKER_MAX_SUBMIT_ORDERS={submit_cap}",
        },
    }
    passed = all(bool(item["pass"]) for item in checks.values())
    return {
        "decision": "CURRENT_REAL_GATES_OK" if passed else "CURRENT_REAL_GATES_NOT_SET",
        "passed": passed,
        "source": env_source,
        "checks": checks,
    }


def normalize_allowed_self_lock(lock: dict[str, Any], allow_active_lock_pid: int) -> dict[str, Any]:
    if allow_active_lock_pid <= 0 or lock.get("decision") != "ACTIVE_LOCK":
        return lock
    metadata = lock.get("metadata", {}) if isinstance(lock.get("metadata"), dict) else {}
    try:
        lock_pid = int(metadata.get("pid", 0) or 0)
    except (TypeError, ValueError):
        lock_pid = 0
    if lock_pid != allow_active_lock_pid:
        return lock
    out = dict(lock)
    out["decision"] = "SELF_LOCK_ALLOWED"
    out["passed"] = True
    checks = dict(out.get("checks", {})) if isinstance(out.get("checks"), dict) else {}
    checks["allowed_active_lock_pid"] = {"pass": True, "detail": f"pid={allow_active_lock_pid}"}
    out["checks"] = checks
    return out


def choose_decision(
    lock: dict[str, Any],
    kill_switch: dict[str, Any],
    session_clock: dict[str, Any],
    current_real_gates: dict[str, Any],
    pre_open: dict[str, Any],
    post_run: dict[str, Any],
    production: dict[str, Any],
    daily_index: Path,
    pre_open_audit: Path,
) -> str:
    if lock.get("decision") not in {"CLEAR", "SELF_LOCK_ALLOWED"}:
        return "LOCK_PRESENT"
    if kill_switch.get("decision") != "CLEAR":
        return "KILL_SWITCH_ACTIVE"
    if production.get("decision") == "READY_FOR_REAL_DAILY":
        return "DAY_COMPLETE"
    if daily_index.exists():
        if post_run.get("decision") == "GO":
            return "RUN_COMPLETE_PRODUCTION_EVIDENCE_INCOMPLETE"
        if post_run.get("decision") == "NEEDS_EVIDENCE":
            return "POST_RUN_NEEDS_EVIDENCE"
        return "POST_RUN_NO_GO"
    if session_clock.get("decision") != "SESSION_OK":
        return str(session_clock.get("decision") or "SESSION_CLOCK_NO_GO")
    if pre_open.get("decision") == "GO":
        if current_real_gates.get("decision") != "CURRENT_REAL_GATES_OK":
            return "CURRENT_REAL_GATES_NOT_SET"
        if pre_open_audit.exists():
            return "READY_TO_START_REAL_DAILY"
        return "READY_TO_START_AFTER_PRE_OPEN_AUDIT_ARCHIVE"
    if pre_open.get("decision") == "NEEDS_EVIDENCE":
        return "PRE_OPEN_NEEDS_EVIDENCE"
    if pre_open.get("decision") == "NO_GO":
        return "PRE_OPEN_NO_GO"
    return "ACTION_REQUIRED"


def decision_severity(decision: str) -> str:
    if decision in OK_DECISIONS:
        return "ok"
    if decision in ATTENTION_DECISIONS:
        return "attention"
    return "blocked"


def next_actions(
    decision: str,
    pre_open: dict[str, Any],
    post_run: dict[str, Any],
    production: dict[str, Any],
    daily_index: dict[str, Any],
    daily_index_state: str,
    daily_index_path: Path,
    kill_switch: dict[str, Any],
    partial_outputs_guard: dict[str, Any],
    session_clock: dict[str, Any],
    current_real_gates: dict[str, Any],
    session_date: str,
) -> list[str]:
    actions: list[str] = []
    partial_actions = supervised_partial_rerun_actions(partial_outputs_guard, session_date)
    if decision == "LOCK_PRESENT":
        actions.append(f".venv/bin/python scripts/check_tqqq_real_daily_lock.py --session-date {session_date}")
        actions.append("If the lock is stale, inspect metadata and account state before manually removing it.")
    elif decision == "KILL_SWITCH_ACTIVE":
        path = str(kill_switch.get("kill_switch_path", "") or "")
        suffix = f" --kill-switch-path {path}" if path else ""
        actions.append(f".venv/bin/python scripts/check_tqqq_real_kill_switch.py check{suffix}")
        actions.append(
            "Inspect the REAL kill switch reason, then clear only with "
            "scripts/check_tqqq_real_kill_switch.py clear --confirm-clear "
            "I_ACCEPT_CLEARING_TQQQ_REAL_KILL_SWITCH."
        )
    elif decision == "SESSION_DATE_NOT_TODAY":
        today_et = str(session_clock.get("today_et", "") or "")
        actions.append(f"Use the current New York session date for REAL daily trading: {today_et}.")
        if today_et:
            actions.append(f".venv/bin/python scripts/summarize_tqqq_real_daily_status.py --session-date {today_et}")
    elif decision == "MARKET_CLOSED":
        reason = str(session_clock.get("market_session", {}).get("closed_reason", "") or "market_closed")
        actions.append(f"No REAL daily launch for {session_date}: US market closed ({reason}).")
        actions.append(f".venv/bin/python scripts/check_tqqq_us_market_session.py --session-date {session_date}")
    elif decision == "MARKET_CALENDAR_ERROR":
        path = str(session_clock.get("market_session", {}).get("override_file", "") or "")
        actions.append(f".venv/bin/python scripts/check_tqqq_us_market_session.py --session-date {session_date}")
        if path:
            actions.append(f"Inspect market calendar override file: {path}")
    elif decision == "CURRENT_REAL_GATES_NOT_SET":
        actions.extend(real_gate_config_actions(current_real_gates))
        actions.append(real_gate_export_action())
        actions.append(real_daily_launch_action(current_real_gates, session_date))
    elif decision == "READY_TO_START_REAL_DAILY":
        actions.extend(partial_actions)
        actions.append(real_daily_launch_action(current_real_gates, session_date))
    elif decision == "READY_TO_START_AFTER_PRE_OPEN_AUDIT_ARCHIVE":
        actions.extend(partial_actions)
        actions.append(
            f".venv/bin/python scripts/audit_tqqq_real_daily_ops.py --session-date {session_date} --phase pre_open"
        )
        actions.append(real_daily_launch_action(current_real_gates, session_date))
    elif decision in {"PRE_OPEN_NEEDS_EVIDENCE", "PRE_OPEN_NO_GO"}:
        if report_mentions(pre_open, "real_gate") and current_real_gates.get("decision") != "CURRENT_REAL_GATES_OK":
            actions.extend(real_gate_config_actions(current_real_gates))
            actions.append(real_gate_export_action())
        actions.extend(partial_actions)
        if partial_actions:
            actions.append(real_daily_launch_action(current_real_gates, session_date))
        else:
            actions.extend(
                normalize_operator_action(str(item), session_date, current_real_gates)
                for item in pre_open.get("next_actions", [])
            )
    elif decision in {"POST_RUN_NEEDS_EVIDENCE", "POST_RUN_NO_GO"}:
        actions.extend(daily_index_recovery_actions(daily_index, daily_index_state, daily_index_path, session_date))
        actions.extend(
            normalize_operator_action(str(item), session_date, current_real_gates)
            for item in post_run.get("next_actions", [])
        )
    elif decision == "RUN_COMPLETE_PRODUCTION_EVIDENCE_INCOMPLETE":
        actions.extend(daily_index_recovery_actions(daily_index, daily_index_state, daily_index_path, session_date))
        actions.extend(normalize_action(str(item), session_date) for item in production.get("next_actions", []))
        actions.append(f".venv/bin/python scripts/audit_tqqq_real_production_readiness.py --session-date {session_date}")
    elif decision == "DAY_COMPLETE":
        actions.append("No required action. Archive/review the generated daily evidence before the next session.")
    else:
        actions.extend(normalize_action(str(item), session_date) for item in production.get("next_actions", []))
    return dedupe(actions)


def daily_index_recovery_actions(
    daily_index: dict[str, Any],
    daily_index_state: str,
    daily_index_path: Path,
    session_date: str,
) -> list[str]:
    summary = daily_index_summary(daily_index, daily_index_state, daily_index_path)
    if summary.get("decision") == "PASS":
        return []
    actions = [f"Inspect daily run index report: {daily_index_path.with_suffix('.md')}"]
    failed_index_checks = summary.get("failed_index_checks", [])
    if failed_index_checks:
        actions.append(
            "Fix daily index evidence checks, then rerun "
            f".venv/bin/python scripts/write_tqqq_daily_run_index.py --mode real --session-date {session_date} "
            "with the same --out-dir/--broker-dir used by the REAL launcher."
        )
    elif daily_index_state != "ok":
        actions.append(f"Rerun the guarded REAL daily launcher or regenerate daily_run_index for {session_date}.")
    return actions


def real_gate_export_action() -> str:
    return (
        "export FUTU_ACC_ID=... NUGGET_TQQQ_REAL_DAILY_ENABLED=1 "
        "NUGGET_ALLOW_REAL_TRADING=1 "
        "NUGGET_REAL_TRADING_CONFIRMATION=I_ACCEPT_REAL_TQQQ_TRADING "
        "BROKER_MAX_SUBMIT_ORDERS=1"
    )


def real_gate_config_actions(current_real_gates: dict[str, Any]) -> list[str]:
    source = current_real_gates.get("source", {}) if isinstance(current_real_gates.get("source"), dict) else {}
    env_file = str(source.get("env_file") or "")
    if not bool(source.get("env_file_loaded")) or not env_file:
        return []
    checks = current_real_gates.get("checks", {}) if isinstance(current_real_gates.get("checks"), dict) else {}
    failed = sorted(
        name
        for name, payload in checks.items()
        if isinstance(payload, dict) and not bool(payload.get("pass"))
    )
    suffix = f": {','.join(failed)}" if failed else ""
    return [f"Review {env_file} and set required REAL gates{suffix}"]


def real_daily_launch_action(current_real_gates: dict[str, Any], session_date: str) -> str:
    source = current_real_gates.get("source", {}) if isinstance(current_real_gates.get("source"), dict) else {}
    env_file = str(source.get("env_file") or "")
    if bool(source.get("env_file_loaded")) and env_file:
        quoted = shlex.quote(env_file)
        return f"set -a && source {quoted} && set +a && bash scripts/run_tqqq_daily_futu_real_trade.sh {session_date}"
    return f"bash scripts/run_tqqq_daily_futu_real_trade.sh {session_date}"


def real_preflight_action(current_real_gates: dict[str, Any], session_date: str) -> str:
    source = current_real_gates.get("source", {}) if isinstance(current_real_gates.get("source"), dict) else {}
    env_file = str(source.get("env_file") or "")
    if current_real_gates.get("decision") == "CURRENT_REAL_GATES_OK" and bool(source.get("env_file_loaded")) and env_file:
        quoted = shlex.quote(env_file)
        return f"set -a && source {quoted} && set +a && bash scripts/run_tqqq_futu_real_preflight.sh {session_date}"
    return f"export FUTU_ACC_ID=... && bash scripts/run_tqqq_futu_real_preflight.sh {session_date}"


def health_snapshot_action(current_real_gates: dict[str, Any], session_date: str) -> str:
    source = current_real_gates.get("source", {}) if isinstance(current_real_gates.get("source"), dict) else {}
    env_file = str(source.get("env_file") or "")
    if current_real_gates.get("decision") == "CURRENT_REAL_GATES_OK" and bool(source.get("env_file_loaded")) and env_file:
        quoted = shlex.quote(env_file)
        return (
            f"set -a && source {quoted} && set +a && "
            f"NUGGET_TQQQ_REAL_HEALTH_SNAPSHOT=1 bash scripts/run_tqqq_futu_real_health_snapshot.sh {session_date}"
        )
    return (
        f"export FUTU_ACC_ID=... NUGGET_TQQQ_REAL_HEALTH_SNAPSHOT=1 && "
        f"bash scripts/run_tqqq_futu_real_health_snapshot.sh {session_date}"
    )


def readiness_action(current_real_gates: dict[str, Any], session_date: str) -> str:
    source = current_real_gates.get("source", {}) if isinstance(current_real_gates.get("source"), dict) else {}
    env_file = str(source.get("env_file") or "")
    suffix = f" --env-file {shlex.quote(env_file)}" if bool(source.get("env_file_loaded")) and env_file else ""
    return f".venv/bin/python scripts/check_tqqq_live_readiness.py --mode real --session-date {session_date}{suffix}"


def normalize_operator_action(action: str, session_date: str, current_real_gates: dict[str, Any]) -> str:
    normalized = normalize_action(action, session_date)
    if "scripts/check_tqqq_live_readiness.py" in normalized and "--mode real" in normalized:
        return readiness_action(current_real_gates, session_date)
    if "scripts/run_tqqq_futu_real_preflight.sh" in normalized:
        return real_preflight_action(current_real_gates, session_date)
    if "scripts/run_tqqq_daily_futu_real_trade.sh" in normalized:
        return real_daily_launch_action(current_real_gates, session_date)
    if "scripts/run_tqqq_futu_real_health_snapshot.sh" in normalized:
        return health_snapshot_action(current_real_gates, session_date)
    return normalized


def supervised_partial_rerun_actions(partial_outputs_guard: dict[str, Any], session_date: str) -> list[str]:
    if partial_outputs_guard.get("decision") != "PARTIAL_OUTPUTS_EXIST":
        return []
    existing = ",".join(sorted((partial_outputs_guard.get("existing_outputs") or {}).keys()))
    suffix = f"  # existing={existing}" if existing else ""
    return [
        f".venv/bin/python scripts/check_tqqq_real_partial_outputs_guard.py --session-date {session_date}{suffix}",
        "export NUGGET_TQQQ_REAL_PARTIAL_RERUN_ALLOWED=1",
    ]


def normalize_action(action: str, session_date: str) -> str:
    return action.replace("${SESSION_DATE}", session_date)


def report_mentions(report: dict[str, Any], needle: str) -> bool:
    for bucket in ("blockers", "missing_evidence"):
        items = report.get(bucket, [])
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            haystack = f"{item.get('name', '')} {item.get('detail', '')}"
            if needle in haystack:
                return True
    return False


def dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def file_brief(path: Path) -> dict[str, Any]:
    exists = path.exists()
    return {
        "path": str(path),
        "exists": exists,
        "is_dir": bool(exists and path.is_dir()),
        "is_file": bool(exists and path.is_file()),
        "size_bytes": int(path.stat().st_size) if exists and path.is_file() else 0,
    }


def component_summary(report: dict[str, Any], *, decision_key: str) -> dict[str, Any]:
    summary = report.get("summary", {}) if isinstance(report.get("summary"), dict) else {}
    return {
        "decision": report.get(decision_key),
        "summary": summary,
        "blockers": first_items(report.get("blockers", [])),
        "missing_evidence": first_items(report.get("missing_evidence", [])),
    }


def session_clock_summary(report: dict[str, Any]) -> dict[str, Any]:
    market = report.get("market_session", {}) if isinstance(report.get("market_session"), dict) else {}
    return {
        "decision": report.get("decision"),
        "passed": report.get("passed"),
        "session_date": report.get("session_date"),
        "today_et": report.get("today_et"),
        "allow_non_today_status": report.get("allow_non_today_status"),
        "is_trading_session": market.get("is_trading_session"),
        "closed_reason": market.get("closed_reason"),
        "early_close": market.get("early_close"),
        "regular_close_hm": market.get("regular_close_hm"),
        "calendar_error": market.get("calendar_error"),
        "override_state": market.get("override_state"),
        "override_applied": market.get("override_applied"),
    }


def session_clock_component_summary(report: dict[str, Any], *, suppress_blockers: bool) -> dict[str, Any]:
    summary = session_clock_summary(report)
    if suppress_blockers or report.get("decision") == "SESSION_OK":
        return {
            "decision": report.get("decision"),
            "summary": summary,
            "blockers": [],
            "missing_evidence": [],
        }
    checks = report.get("checks", {}) if isinstance(report.get("checks"), dict) else {}
    blockers = []
    for name, payload in checks.items():
        if not isinstance(payload, dict) or bool(payload.get("pass")):
            continue
        blockers.append(
            {
                "name": str(name),
                "detail": str(payload.get("detail", "")),
                "evidence_path": str(report.get("market_session", {}).get("override_file", "")),
            }
        )
    return {
        "decision": report.get("decision"),
        "summary": summary,
        "blockers": blockers,
        "missing_evidence": [],
    }


def current_real_gates_summary(report: dict[str, Any]) -> dict[str, Any]:
    checks = report.get("checks", {}) if isinstance(report.get("checks"), dict) else {}
    source = report.get("source", {}) if isinstance(report.get("source"), dict) else {}
    failed = [
        name
        for name, payload in checks.items()
        if isinstance(payload, dict) and not bool(payload.get("pass"))
    ]
    return {
        "decision": report.get("decision"),
        "passed": report.get("passed"),
        "source": source.get("source", "process_env"),
        "env_file": source.get("env_file", ""),
        "env_file_loaded": source.get("env_file_loaded", False),
        "failed_checks": failed,
        "daily_enabled": check_state(checks, "real_gate_daily_enabled"),
        "allow_trading": check_state(checks, "real_gate_allow_trading"),
        "confirmation": check_state(checks, "real_gate_confirmation"),
        "acc_id": check_state(checks, "real_gate_acc_id"),
        "broker_max_submit_orders": check_state(checks, "broker_max_submit_orders_positive"),
    }


def current_real_gates_component_summary(report: dict[str, Any], *, suppress_blockers: bool) -> dict[str, Any]:
    summary = current_real_gates_summary(report)
    if suppress_blockers or report.get("decision") == "CURRENT_REAL_GATES_OK":
        return {
            "decision": report.get("decision"),
            "summary": summary,
            "blockers": [],
            "missing_evidence": [],
        }
    checks = report.get("checks", {}) if isinstance(report.get("checks"), dict) else {}
    blockers = []
    for name, payload in checks.items():
        if not isinstance(payload, dict) or bool(payload.get("pass")):
            continue
        blockers.append({"name": str(name), "detail": str(payload.get("detail", "")), "evidence_path": ""})
    return {
        "decision": report.get("decision"),
        "summary": summary,
        "blockers": blockers,
        "missing_evidence": [],
    }


def check_state(checks: dict[str, Any], name: str) -> str:
    payload = checks.get(name, {}) if isinstance(checks.get(name), dict) else {}
    return "pass" if bool(payload.get("pass")) else str(payload.get("detail", "missing"))


def is_positive_integer(value: Any) -> bool:
    text = str(value or "")
    if not text.isdigit():
        return False
    return int(text) > 0


def kill_switch_summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "decision": report.get("decision"),
        "passed": report.get("passed"),
        "active": report.get("active"),
        "state": report.get("state"),
        "path": report.get("kill_switch_path"),
    }


def launchd_status_summary(report: dict[str, Any], *, scope: str) -> dict[str, Any]:
    raw_decision = str(report.get("decision", ""))
    display_decision = "RENDERED_OK" if scope == "rendered_artifact" and raw_decision == "INSTALLED_OK" else raw_decision
    env_gate_summary = report.get("env_gate_summary", {}) if isinstance(report.get("env_gate_summary"), dict) else {}
    return {
        "scope": scope,
        "decision": display_decision,
        "raw_decision": raw_decision,
        "passed": report.get("passed"),
        "plist_state": report.get("plist_state"),
        "plist_path": report.get("plist_path"),
        "env_file": report.get("env_file"),
        "env_ready_for_real_launch": env_gate_summary.get("ready_for_real_launch"),
        "env_gate_summary": {
            "env_file_state": env_gate_summary.get("env_file_state"),
            "ready_for_real_launch": env_gate_summary.get("ready_for_real_launch"),
            "launchd_disabled": env_gate_summary.get("launchd_disabled"),
            "failed_real_gates": env_gate_summary.get("failed_real_gates", []),
            "parse_warning_count": env_gate_summary.get("parse_warning_count", 0),
        },
        "failed_checks": report.get("failed_checks", []),
    }


def launchd_tick_summary(report: dict[str, Any]) -> dict[str, Any]:
    summary = report.get("summary", {}) if isinstance(report.get("summary"), dict) else {}
    return {
        "decision": report.get("decision"),
        "passed": report.get("passed"),
        "event_count": int(summary.get("event_count", 0) or 0),
        "last_event": summary.get("last_event", {}),
        "failed_checks": report.get("failed_checks", []),
        "events_jsonl": report.get("events_jsonl"),
        "latest_json": report.get("latest_json"),
    }


def partial_outputs_summary(report: dict[str, Any]) -> dict[str, Any]:
    existing = sorted((report.get("existing_outputs") or {}).keys())
    diagnostic_outputs = report.get("diagnostic_outputs") or {}
    diagnostic = sorted(diagnostic_outputs.keys())
    return {
        "decision": report.get("decision"),
        "passed": report.get("passed"),
        "existing_output_count": int(len(existing)),
        "existing_outputs": existing[:24],
        "diagnostic_output_count": int(len(diagnostic)),
        "diagnostic_outputs": diagnostic[:24],
        "diagnostic_refusals": diagnostic_refusals(diagnostic_outputs),
        "allow_partial_rerun": report.get("allow_partial_rerun"),
        "daily_out_dir": report.get("daily_out_dir"),
    }


def diagnostic_refusals(diagnostic_outputs: dict[str, Any]) -> list[dict[str, Any]]:
    refusals: list[dict[str, Any]] = []
    for name, payload in sorted(diagnostic_outputs.items()):
        if not isinstance(payload, dict):
            continue
        fields = payload.get("report_fields", {}) if isinstance(payload.get("report_fields"), dict) else {}
        reason_code = fields.get("refusal_reason_code")
        if not reason_code:
            continue
        refusals.append(
            {
                "name": name,
                "kind": fields.get("refusal_kind"),
                "reason_code": reason_code,
                "broker_calls_executed": fields.get("refusal_broker_calls_executed"),
                "path": payload.get("path"),
            }
        )
    return refusals[:12]


def partial_outputs_component_summary(report: dict[str, Any], *, suppress_blockers: bool) -> dict[str, Any]:
    summary = partial_outputs_summary(report)
    if suppress_blockers:
        return {
            "decision": "NOT_APPLICABLE_AFTER_DAY_COMPLETE",
            "summary": summary,
            "blockers": [],
            "missing_evidence": [],
        }
    if report.get("decision") != "PARTIAL_OUTPUTS_EXIST":
        return {
            "decision": report.get("decision"),
            "summary": summary,
            "blockers": [],
            "missing_evidence": [],
        }
    existing = ",".join(summary["existing_outputs"])
    return {
        "decision": report.get("decision"),
        "summary": summary,
        "blockers": [
            {
                "name": "partial_outputs_guard",
                "detail": f"decision=PARTIAL_OUTPUTS_EXIST existing={existing}",
                "evidence_path": str(report.get("daily_out_dir", "")),
            }
        ],
        "missing_evidence": [],
    }


def daily_index_summary(report: dict[str, Any], state: str, path: Path) -> dict[str, Any]:
    failed_index_checks = report.get("failed_index_checks", [])
    if not isinstance(failed_index_checks, list):
        failed_index_checks = [{"check": "failed_index_checks_schema", "detail": "not_list"}]
    failed_daily_checks = report.get("failed_checks", [])
    if not isinstance(failed_daily_checks, list):
        failed_daily_checks = [{"check": "failed_checks_schema", "detail": "not_list"}]
    status = str(report.get("status", "")) if state == "ok" else ""
    if state != "ok":
        decision = "MISSING"
    elif status == "PASS" and not failed_index_checks and not failed_daily_checks:
        decision = "PASS"
    else:
        decision = "FAIL"
    evidence = report.get("index_evidence", {}) if isinstance(report.get("index_evidence"), dict) else {}
    calc_summary = evidence.get("calc_log_summary", {}) if isinstance(evidence.get("calc_log_summary"), dict) else {}
    order_summary = (
        evidence.get("order_record_summary", {}) if isinstance(evidence.get("order_record_summary"), dict) else {}
    )
    order_missing_value_rows = 0
    order_missing_columns: list[str] = []
    for key, payload in order_summary.items():
        if not isinstance(payload, dict):
            continue
        missing_columns = payload.get("missing_required_columns", [])
        if isinstance(missing_columns, list) and missing_columns:
            order_missing_columns.append(f"{key}:{len(missing_columns)}")
        value_summary = (
            payload.get("missing_required_value_summary", {})
            if isinstance(payload.get("missing_required_value_summary"), dict)
            else {}
        )
        try:
            order_missing_value_rows += int(value_summary.get("rows_with_missing_required_values") or 0)
        except (TypeError, ValueError):
            order_missing_value_rows += 1
    return {
        "decision": decision,
        "state": state,
        "path": str(path),
        "status": status,
        "daily_check_passed": report.get("daily_check_passed") if state == "ok" else None,
        "failed_index_check_count": int(len(failed_index_checks)),
        "failed_index_checks": [
            str(item.get("check", item)) if isinstance(item, dict) else str(item)
            for item in failed_index_checks[:12]
        ],
        "failed_daily_check_count": int(len(failed_daily_checks)),
        "failed_daily_checks": [
            str(item.get("check", item)) if isinstance(item, dict) else str(item)
            for item in failed_daily_checks[:12]
        ],
        "calc_ready_events": calc_summary.get("live_signal_engine_ready_rows"),
        "calc_model_bundle_loaded": calc_summary.get("latest_ready_model_bundle_loaded"),
        "order_missing_value_rows": int(order_missing_value_rows),
        "order_missing_columns": order_missing_columns[:12],
    }


def daily_index_component_summary(
    report: dict[str, Any],
    *,
    state: str,
    path: Path,
    suppress_missing: bool,
) -> dict[str, Any]:
    summary = daily_index_summary(report, state, path)
    if suppress_missing and state != "ok":
        return {
            "decision": "NOT_AVAILABLE_PRE_RUN",
            "summary": summary,
            "blockers": [],
            "missing_evidence": [],
        }
    if state != "ok":
        return {
            "decision": "MISSING",
            "summary": summary,
            "blockers": [],
            "missing_evidence": [
                {
                    "name": "daily_index_exists",
                    "detail": state,
                    "evidence_path": str(path),
                }
            ],
        }
    blockers: list[dict[str, str]] = []
    if summary["status"] != "PASS":
        blockers.append(
            {
                "name": "daily_index_status_pass",
                "detail": str(summary["status"]),
                "evidence_path": str(path),
            }
        )
    for item in (report.get("failed_index_checks", []) if isinstance(report.get("failed_index_checks"), list) else []):
        if isinstance(item, dict):
            name = str(item.get("check", "failed_index_check"))
            detail = str(item.get("detail", ""))
        else:
            name = str(item)
            detail = ""
        blockers.append(
            {
                "name": f"failed_index_check:{name}",
                "detail": detail,
                "evidence_path": str(path),
            }
        )
    for item in (report.get("failed_checks", []) if isinstance(report.get("failed_checks"), list) else []):
        if isinstance(item, dict):
            name = str(item.get("check", "failed_daily_check"))
            detail = str(item.get("detail", ""))
        else:
            name = str(item)
            detail = ""
        blockers.append(
            {
                "name": f"failed_daily_check:{name}",
                "detail": detail,
                "evidence_path": str(path),
            }
        )
    return {
        "decision": summary["decision"],
        "summary": summary,
        "blockers": blockers,
        "missing_evidence": [],
    }


def first_items(value: Any, limit: int = 8) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    result: list[dict[str, str]] = []
    for item in value[:limit]:
        if not isinstance(item, dict):
            continue
        result.append(
            {
                "name": str(item.get("name", "")),
                "detail": str(item.get("detail", "")),
                "evidence_path": str(item.get("evidence_path", "")),
            }
        )
    return result


def aggregate_component_status(component_status: dict[str, dict[str, Any]]) -> dict[str, Any]:
    blockers: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []
    components_with_blockers: list[str] = []
    components_with_missing: list[str] = []
    for component, payload in component_status.items():
        component_blockers = payload.get("blockers", [])
        component_missing = payload.get("missing_evidence", [])
        if component_blockers:
            components_with_blockers.append(component)
            blockers.extend(prefix_component_items(component, component_blockers))
        if component_missing:
            components_with_missing.append(component)
            missing.extend(prefix_component_items(component, component_missing))
    return {
        "components_with_blockers": components_with_blockers,
        "components_with_missing_evidence": components_with_missing,
        "blockers": blockers,
        "missing_evidence": missing,
    }


def prefix_component_items(component: str, items: Any, limit: int = 24) -> list[dict[str, str]]:
    if not isinstance(items, list):
        return []
    result: list[dict[str, str]] = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", ""))
        result.append(
            {
                "component": component,
                "name": f"{component}:{name}" if name else component,
                "detail": str(item.get("detail", "")),
                "evidence_path": str(item.get("evidence_path", "")),
            }
        )
    return result


def render_markdown(status: dict[str, Any]) -> str:
    lines = [
        "# TQQQ REAL Daily Operator Status",
        "",
        f"- generated_at_utc: `{status['generated_at_utc']}`",
        f"- session_date: `{status['session_date']}`",
        f"- decision: `{status['decision']}`",
        f"- severity: `{status['severity']}`",
        f"- passed: `{status['passed']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in status.get("summary", {}).items():
        lines.append(f"- {key}: `{value}`")
    if status.get("blockers"):
        lines.extend(["", "## Blockers", ""])
        for item in status["blockers"]:
            lines.append(f"- `{item['name']}`: {item['detail']}")
    if status.get("missing_evidence"):
        lines.extend(["", "## Missing Evidence", ""])
        for item in status["missing_evidence"]:
            lines.append(f"- `{item['name']}`: {item['detail']}")
    lines.extend(
        [
            "",
            "## Automation Controls",
            "",
        ]
    )
    lines.extend(
        [
            f"- session_clock: `{status['automation']['session_clock'].get('decision')}` "
            f"session_date=`{status['automation']['session_clock'].get('session_date')}` "
            f"today_et=`{status['automation']['session_clock'].get('today_et')}` "
            f"is_trading_session=`{status['automation']['session_clock'].get('is_trading_session')}`",
            f"- current_real_gates: `{status['automation']['current_real_gates'].get('decision')}` "
            f"source=`{status['automation']['current_real_gates'].get('source')}` "
            f"env_file_loaded=`{status['automation']['current_real_gates'].get('env_file_loaded')}` "
            f"failed_checks=`{','.join(status['automation']['current_real_gates'].get('failed_checks', []))}`",
            f"- kill_switch: `{status['automation']['kill_switch'].get('decision')}` "
            f"active=`{status['automation']['kill_switch'].get('active')}`",
            f"- launchd_rendered: `{status['automation']['launchd_rendered_status'].get('decision')}` "
            f"plist_state=`{status['automation']['launchd_rendered_status'].get('plist_state')}` "
            f"env_ready=`{status['automation']['launchd_rendered_status'].get('env_ready_for_real_launch')}`",
            f"- launchd_installed: `{status['automation']['launchd_installed_status'].get('decision')}` "
            f"plist_state=`{status['automation']['launchd_installed_status'].get('plist_state')}` "
            f"env_ready=`{status['automation']['launchd_installed_status'].get('env_ready_for_real_launch')}`",
            f"- launchd_tick_events: `{status['automation']['launchd_tick_events'].get('decision')}` "
            f"event_count=`{status['automation']['launchd_tick_events'].get('event_count')}`",
            f"- partial_outputs_guard: `{status['automation']['partial_outputs_guard'].get('decision')}` "
            f"existing_output_count=`{status['automation']['partial_outputs_guard'].get('existing_output_count')}` "
            f"diagnostic_output_count=`{status['automation']['partial_outputs_guard'].get('diagnostic_output_count')}`",
            f"- daily_index: `{status['automation']['daily_index'].get('decision')}` "
            f"status=`{status['automation']['daily_index'].get('status')}` "
            f"failed_index_check_count=`{status['automation']['daily_index'].get('failed_index_check_count')}` "
            f"order_missing_value_rows=`{status['automation']['daily_index'].get('order_missing_value_rows')}`",
            "",
            "## Component Status",
            "",
        ]
    )
    for name, payload in status["component_status"].items():
        lines.append(f"- {name}: `{payload.get('decision')}`")
        summary = payload.get("summary", {})
        if isinstance(summary, dict) and summary:
            summary_text = ", ".join(f"{key}={value}" for key, value in summary.items())
            lines.append(f"  - summary: {summary_text}")
        for label in ("blockers", "missing_evidence"):
            items = payload.get(label, [])
            if items:
                rendered = "; ".join(f"{item['name']} ({item['detail']})" for item in items)
                lines.append(f"  - {label}: {rendered}")
    diagnostic_refusals = status["automation"]["partial_outputs_guard"].get("diagnostic_refusals", [])
    if diagnostic_refusals:
        lines.extend(["", "## Diagnostic Refusals", ""])
        for item in diagnostic_refusals:
            lines.append(
                f"- `{item.get('name')}`: kind=`{item.get('kind')}` "
                f"reason_code=`{item.get('reason_code')}` "
                f"broker_calls_executed=`{item.get('broker_calls_executed')}` "
                f"path=`{item.get('path')}`"
            )
    lines.extend(["", "## Next Actions", ""])
    for action in status["next_actions"]:
        lines.append(f"- {action}")
    lines.extend(["", "## Evidence", ""])
    for name, payload in status["evidence"].items():
        lines.append(
            f"- {name}: exists=`{payload['exists']}` is_file=`{payload['is_file']}` "
            f"is_dir=`{payload['is_dir']}` size=`{payload['size_bytes']}` path=`{payload['path']}`"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    status = build_status(args)
    out_dir = Path(status["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"real_daily_status_{status['session_date']}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(status), encoding="utf-8")
    print(json.dumps({"status": str(json_path), "report": str(md_path), "decision": status["decision"]}, indent=2))
    if status["decision"] in OK_DECISIONS:
        return 0
    if status["decision"] in ATTENTION_DECISIONS:
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
