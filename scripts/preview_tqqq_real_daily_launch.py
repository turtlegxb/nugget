#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.check_tqqq_real_daily_lock import build_check as build_lock_check
from scripts.check_tqqq_real_completed_run_guard import build_guard as build_completed_run_guard
from scripts.check_tqqq_real_partial_outputs_guard import build_guard as build_partial_outputs_guard
from scripts.check_tqqq_real_kill_switch import DEFAULT_KILL_SWITCH_PATH, build_check as build_kill_switch_check
from scripts.check_tqqq_real_launchd_status import read_env_assignments
from scripts.tqqq_live_config import CURRENT_STRATEGY_DIR


NY_TZ = ZoneInfo("America/New_York")
DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_real_launch_preview"
DEFAULT_REAL_ROOT = ROOT_DIR / "data/live/tqqq_futu_real_trade"
DEFAULT_READINESS_ROOT = ROOT_DIR / "data/live/tqqq_readiness"
DEFAULT_PREFLIGHT_ROOT = ROOT_DIR / "data/live/tqqq_real_preflight"
DEFAULT_HEALTH_ROOT = ROOT_DIR / "data/live/tqqq_real_health_snapshot"
DEFAULT_OPS_AUDIT_ROOT = ROOT_DIR / "data/live/tqqq_real_ops_audit"
DEFAULT_PRODUCTION_ROOT = ROOT_DIR / "data/live/tqqq_real_production_readiness"
DEFAULT_STATUS_ROOT = ROOT_DIR / "data/live/tqqq_real_daily_status"
DEFAULT_EVIDENCE_ROOT = ROOT_DIR / "data/live/tqqq_real_evidence_bundle"
DEFAULT_PRETRADE_ROOT = ROOT_DIR / "data/live/tqqq_real_pretrade_checklist"
DEFAULT_LAUNCH_REFUSAL_ROOT = ROOT_DIR / "data/live/tqqq_real_launch_refusal"
DEFAULT_ARTIFACT = CURRENT_STRATEGY_DIR / "futu_live_deployment_artifact.json"
DEFAULT_MODEL_BUNDLE = CURRENT_STRATEGY_DIR / "futu_live_model_bundle.joblib"
REAL_CONFIRMATION_PHRASE = "I_ACCEPT_REAL_TQQQ_TRADING"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only launch preview for the guarded TQQQ REAL daily runner.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--daily-out-dir", type=Path)
    parser.add_argument("--lock-dir", type=Path)
    parser.add_argument("--launch-preview-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--readiness-root", type=Path, default=DEFAULT_READINESS_ROOT)
    parser.add_argument("--pretrade-root", type=Path, default=DEFAULT_PRETRADE_ROOT)
    parser.add_argument("--launch-refusal-root", type=Path, default=DEFAULT_LAUNCH_REFUSAL_ROOT)
    parser.add_argument("--preflight-root", type=Path, default=DEFAULT_PREFLIGHT_ROOT)
    parser.add_argument("--health-root", type=Path, default=DEFAULT_HEALTH_ROOT)
    parser.add_argument("--ops-audit-root", type=Path, default=DEFAULT_OPS_AUDIT_ROOT)
    parser.add_argument("--production-root", type=Path, default=DEFAULT_PRODUCTION_ROOT)
    parser.add_argument("--status-root", type=Path, default=DEFAULT_STATUS_ROOT)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    parser.add_argument("--current-run-log", type=Path)
    parser.add_argument("--live-deployment-artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--live-model-bundle", type=Path, default=DEFAULT_MODEL_BUNDLE)
    parser.add_argument("--kill-switch-path", type=Path, default=DEFAULT_KILL_SWITCH_PATH)
    parser.add_argument(
        "--env-file",
        type=Path,
        help="Optional REAL launchd env file. Values in the file override the current process env for preview gates.",
    )
    parser.add_argument("--skip-pretrade-checklist-gate", action="store_true")
    parser.add_argument("--allow-non-today-preview", action="store_true")
    parser.add_argument("--allow-active-lock-pid", type=int, default=0)
    return parser.parse_args()


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def build_preview(args: argparse.Namespace, *, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    if env is None:
        env, env_source = real_env_source(getattr(args, "env_file", None))
    else:
        env = {str(key): str(value) for key, value in env.items()}
        env_source = {
            "source": "provided_mapping",
            "env_file": "",
            "exists": None,
            "parse_ok": None,
            "parse_warning_count": 0,
            "parse_warnings": [],
        }
    session_date = str(args.session_date)
    today_et = datetime.now(NY_TZ).date().isoformat()
    out_dir = resolve(args.out_dir, Path(args.out_root) / session_date)
    daily_out_dir = resolve(args.daily_out_dir, DEFAULT_REAL_ROOT / session_date)
    lock_dir = resolve(args.lock_dir, daily_out_dir / ".real_daily_run.lock")
    artifact = resolve(args.live_deployment_artifact, DEFAULT_ARTIFACT)
    model_bundle = resolve(args.live_model_bundle, DEFAULT_MODEL_BUNDLE)
    launch_preview_root = resolve(getattr(args, "launch_preview_root", None), DEFAULT_OUT_ROOT)
    readiness_root = resolve(getattr(args, "readiness_root", None), DEFAULT_READINESS_ROOT)
    pretrade_root = resolve(getattr(args, "pretrade_root", None), DEFAULT_PRETRADE_ROOT)
    launch_refusal_root = resolve(getattr(args, "launch_refusal_root", None), DEFAULT_LAUNCH_REFUSAL_ROOT)
    preflight_root = resolve(getattr(args, "preflight_root", None), DEFAULT_PREFLIGHT_ROOT)
    health_root = resolve(getattr(args, "health_root", None), DEFAULT_HEALTH_ROOT)
    ops_audit_root = resolve(args.ops_audit_root, DEFAULT_OPS_AUDIT_ROOT)
    production_root = resolve(getattr(args, "production_root", None), DEFAULT_PRODUCTION_ROOT)
    status_root = resolve(getattr(args, "status_root", None), DEFAULT_STATUS_ROOT)
    evidence_root = resolve(args.evidence_root, DEFAULT_EVIDENCE_ROOT)
    current_run_log = resolve(getattr(args, "current_run_log", None), Path()) if getattr(args, "current_run_log", None) else None
    kill_switch_path = resolve(args.kill_switch_path, DEFAULT_KILL_SWITCH_PATH)
    paths = expected_paths(session_date, daily_out_dir, ops_audit_root=ops_audit_root, evidence_root=evidence_root)
    checks: list[dict[str, Any]] = []

    kill_switch = build_kill_switch_check(kill_switch_path)
    add_check(
        checks,
        "real_kill_switch_clear",
        pass_fail(bool(kill_switch.get("passed"))),
        f"decision={kill_switch.get('decision')} path={kill_switch.get('kill_switch_path')}",
    )

    add_check(
        checks,
        "session_date_is_today_et",
        pass_fail(bool(args.allow_non_today_preview) or session_date == today_et),
        f"session_date={session_date} today_et={today_et}",
    )
    if getattr(args, "env_file", None) and env_source.get("source") == "env_file_overlay":
        add_check(checks, "real_env_file_exists", pass_fail(bool(env_source.get("exists"))), str(env_source.get("env_file", "")))
        add_check(
            checks,
            "real_env_file_parse",
            pass_fail(bool(env_source.get("parse_ok"))),
            str(env_source.get("read_error") or f"warnings={env_source.get('parse_warning_count', 0)}"),
        )
    add_check(
        checks,
        "real_gate_daily_enabled",
        pass_fail(env.get("NUGGET_TQQQ_REAL_DAILY_ENABLED") == "1"),
        f"NUGGET_TQQQ_REAL_DAILY_ENABLED={env.get('NUGGET_TQQQ_REAL_DAILY_ENABLED', '')}",
    )
    add_check(
        checks,
        "real_gate_allow_trading",
        pass_fail(env.get("NUGGET_ALLOW_REAL_TRADING") == "1"),
        f"NUGGET_ALLOW_REAL_TRADING={env.get('NUGGET_ALLOW_REAL_TRADING', '')}",
    )
    add_check(
        checks,
        "real_gate_confirmation",
        pass_fail(env.get("NUGGET_REAL_TRADING_CONFIRMATION") == REAL_CONFIRMATION_PHRASE),
        "set" if env.get("NUGGET_REAL_TRADING_CONFIRMATION") else "missing",
    )
    acc_id = str(env.get("FUTU_ACC_ID", ""))
    add_check(checks, "real_gate_acc_id", pass_fail(bool(acc_id and acc_id != "0")), "set" if acc_id else "missing")

    submit_cap = str(env.get("BROKER_MAX_SUBMIT_ORDERS", "1"))
    add_check(
        checks,
        "broker_max_submit_orders_positive",
        pass_fail(is_positive_integer(submit_cap)),
        f"BROKER_MAX_SUBMIT_ORDERS={submit_cap}",
    )

    fuse = str(env.get("MAX_BROKER_SYNC_FAILURES", "3"))
    add_check(
        checks,
        "broker_sync_failure_fuse_valid",
        pass_fail(bool(re.fullmatch(r"[0-9]+", fuse))),
        f"MAX_BROKER_SYNC_FAILURES={fuse}",
    )
    add_check(
        checks,
        "live_deployment_artifact_exists",
        pass_fail(artifact.exists() and artifact.is_file() and artifact.stat().st_size > 0),
        str(artifact),
    )
    add_check(
        checks,
        "live_model_bundle_exists",
        pass_fail(model_bundle.exists() and model_bundle.is_file() and model_bundle.stat().st_size > 0),
        str(model_bundle),
    )
    add_check(
        checks,
        "daily_output_parent_writable",
        pass_fail(parent_writable(daily_out_dir)),
        str(nearest_existing_parent(daily_out_dir.parent)),
    )
    pretrade_report = pretrade_checklist_report(pretrade_root, session_date)
    if bool(getattr(args, "skip_pretrade_checklist_gate", False)):
        add_check(
            checks,
            "pretrade_checklist_gate_skipped",
            "pass",
            "skip_pretrade_checklist_gate=true",
            required=False,
        )
    else:
        add_pretrade_checks(checks, pretrade_report)

    lock_report = build_lock_check(
        argparse.Namespace(session_date=session_date, out_root=daily_out_dir.parent, out_dir=daily_out_dir, lock_dir=lock_dir)
    )
    lock_allowed = lock_is_clear_or_allowed(lock_report, int(args.allow_active_lock_pid or 0))
    add_check(
        checks,
        "daily_lock_clear",
        pass_fail(lock_allowed),
        str(lock_report.get("decision", "")) + (" allowed_active_lock_pid=true" if lock_allowed and lock_report.get("decision") != "CLEAR" else ""),
    )

    rerun_allowed = env.get("NUGGET_TQQQ_REAL_RERUN_ALLOWED") == "1"
    partial_rerun_allowed = env.get("NUGGET_TQQQ_REAL_PARTIAL_RERUN_ALLOWED") == "1" or rerun_allowed
    completed_guard = build_completed_run_guard(
        argparse.Namespace(
            session_date=session_date,
            daily_out_dir=daily_out_dir,
            ops_audit_root=ops_audit_root,
            evidence_root=evidence_root,
            allow_rerun=rerun_allowed,
        )
    )
    completed_markers = list(completed_guard.get("completed_markers", []))
    add_check(
        checks,
        "completed_run_guard",
        pass_fail(bool(completed_guard.get("passed"))),
        "decision=" + str(completed_guard.get("decision")) + " existing=" + ",".join(completed_markers),
    )
    partial_guard = build_partial_outputs_guard(
        argparse.Namespace(
            session_date=session_date,
            daily_out_dir=daily_out_dir,
            launch_preview_root=launch_preview_root,
            readiness_root=readiness_root,
            pretrade_root=pretrade_root,
            launch_refusal_root=launch_refusal_root,
            preflight_root=preflight_root,
            health_root=health_root,
            allow_partial_rerun=partial_rerun_allowed,
            ops_audit_root=ops_audit_root,
            production_root=production_root,
            status_root=status_root,
            evidence_root=evidence_root,
            current_run_log=current_run_log,
        )
    )
    partial_outputs = sorted((partial_guard.get("existing_outputs") or {}).keys())
    add_check(
        checks,
        "partial_outputs_guard",
        pass_fail(bool(partial_guard.get("passed"))),
        "decision=" + str(partial_guard.get("decision")) + " existing=" + ",".join(partial_outputs),
    )

    failed = [item for item in checks if item["required"] and item["status"] == "fail"]
    decision = "NO_GO" if failed else "READY_TO_LAUNCH"
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "today_et": today_et,
        "decision": decision,
        "passed": decision == "READY_TO_LAUNCH",
        "out_dir": str(out_dir),
        "daily_out_dir": str(daily_out_dir),
        "lock_dir": str(lock_dir),
        "config": {
            "env_source": env_source.get("source"),
            "env_file": env_source.get("env_file", ""),
            "env_file_parse_ok": env_source.get("parse_ok"),
            "quote_session": env.get("QUOTE_SESSION", "ALL"),
            "bootstrap_bars": env.get("BOOTSTRAP_BARS", "240"),
            "duration_seconds": env.get("DURATION_SECONDS", "25200"),
            "max_orders": env.get("MAX_ORDERS", "0"),
            "broker_poll_seconds": env.get("BROKER_POLL_SECONDS", "15"),
            "broker_order_session": env.get("BROKER_ORDER_SESSION", "RTH"),
            "broker_max_submit_orders": submit_cap,
            "max_broker_sync_failures": fuse,
            "rerun_allowed": rerun_allowed,
            "partial_rerun_allowed": partial_rerun_allowed,
        },
        "paths": {key: str(path) for key, path in paths.items()},
        "lock_report": lock_report,
        "kill_switch": kill_switch,
        "pretrade_checklist": pretrade_report,
        "completed_run_guard": completed_guard,
        "partial_outputs_guard": partial_guard,
        "completed_markers": completed_markers,
        "partial_outputs": partial_outputs,
        "blockers": summarize_items(failed),
        "next_actions": next_actions(failed, session_date),
        "checks": checks,
    }


def real_env_source(env_file: Path | None) -> tuple[dict[str, str], dict[str, Any]]:
    process_env = {str(key): str(value) for key, value in os.environ.items()}
    if env_file is None:
        return process_env, {
            "source": "process_env",
            "env_file": "",
            "exists": None,
            "parse_ok": None,
            "parse_warning_count": 0,
            "parse_warnings": [],
        }

    path = resolve(env_file, Path())
    if not path.exists():
        return process_env, {
            "source": "env_file_overlay",
            "env_file": str(path),
            "exists": False,
            "parse_ok": False,
            "parse_warning_count": 0,
            "parse_warnings": [],
            "read_error": "missing",
        }

    env_values, parse_warnings, read_error = read_env_assignments(path)
    effective = dict(process_env)
    effective.update(env_values)
    return effective, {
        "source": "env_file_overlay",
        "env_file": str(path),
        "exists": True,
        "parse_ok": read_error == "",
        "parse_warning_count": len(parse_warnings),
        "parse_warnings": parse_warnings,
        "read_error": read_error,
        "keys_loaded": sorted(env_values),
    }


def expected_paths(session_date: str, daily_out_dir: Path, *, ops_audit_root: Path, evidence_root: Path) -> dict[str, Path]:
    broker_dir = daily_out_dir / "broker_real"
    return {
        "daily_out_dir": daily_out_dir,
        "broker_dir": broker_dir,
        "lock_dir": daily_out_dir / ".real_daily_run.lock",
        "run_log_dir": daily_out_dir / "logs",
        "manifest": daily_out_dir / f"daily_run_manifest_{session_date}.json",
        "calc_logs": daily_out_dir / f"calc_logs_{session_date}.jsonl",
        "local_orders": daily_out_dir / f"paper_orders_{session_date}.csv",
        "local_trades": daily_out_dir / f"paper_trades_{session_date}.csv",
        "broker_orders": broker_dir / f"futu_real_broker_orders_{session_date}.csv",
        "broker_submit_results": broker_dir / f"futu_real_submit_results_{session_date}.csv",
        "broker_exit_submit_results": broker_dir / f"futu_real_exit_submit_results_{session_date}.csv",
        "daily_index": daily_out_dir / f"daily_run_index_{session_date}.json",
        "post_run_ops_audit": ops_audit_root / session_date / f"real_ops_audit_post_run_{session_date}.json",
        "evidence_bundle": evidence_root / session_date / f"real_evidence_bundle_{session_date}.json",
    }


def pretrade_checklist_report(pretrade_root: Path, session_date: str) -> dict[str, Any]:
    checklist_path = pretrade_root / session_date / f"real_pretrade_checklist_{session_date}.json"
    bundle_link_path = pretrade_root / session_date / f"real_pretrade_checklist_bundle_link_{session_date}.json"
    checklist = read_json(checklist_path)
    bundle_link = read_json(bundle_link_path)
    return {
        "checklist_path": str(checklist_path),
        "bundle_link_path": str(bundle_link_path),
        "checklist_exists": checklist_path.is_file() and checklist_path.stat().st_size > 0,
        "bundle_link_exists": bundle_link_path.is_file() and bundle_link_path.stat().st_size > 0,
        "decision": checklist.get("decision"),
        "passed": checklist.get("passed"),
        "session_date": checklist.get("session_date"),
        "broker_calls_executed": checklist.get("broker_calls_executed"),
        "bundle_link_hash_matches": bundle_link.get("hash_matches"),
        "bundle_link_session_date": bundle_link.get("session_date"),
    }


def add_pretrade_checks(checks: list[dict[str, Any]], report: dict[str, Any]) -> None:
    allowed_decisions = {"READY_FOR_BROKER_PREFLIGHT", "READY_FOR_REAL_DAILY_START", "DAY_COMPLETE"}
    add_check(
        checks,
        "pretrade_checklist_exists",
        pass_fail(bool(report.get("checklist_exists"))),
        str(report.get("checklist_path", "")),
    )
    add_check(
        checks,
        "pretrade_checklist_passed",
        pass_fail(report.get("passed") is True),
        f"passed={report.get('passed')}",
    )
    add_check(
        checks,
        "pretrade_checklist_decision",
        pass_fail(str(report.get("decision") or "") in allowed_decisions),
        f"decision={report.get('decision')}",
    )
    session_date = str(Path(str(report.get("checklist_path", ""))).stem).removeprefix("real_pretrade_checklist_")
    add_check(
        checks,
        "pretrade_checklist_session_date",
        pass_fail(str(report.get("session_date") or "") == session_date),
        f"checklist_session_date={report.get('session_date')} expected={session_date}",
    )
    add_check(
        checks,
        "pretrade_checklist_no_broker_calls",
        pass_fail(report.get("broker_calls_executed") is False),
        f"broker_calls_executed={report.get('broker_calls_executed')}",
    )
    add_check(
        checks,
        "pretrade_checklist_bundle_link_exists",
        pass_fail(bool(report.get("bundle_link_exists"))),
        str(report.get("bundle_link_path", "")),
    )
    add_check(
        checks,
        "pretrade_checklist_bundle_link_hash_matches",
        pass_fail(report.get("bundle_link_hash_matches") is True),
        f"hash_matches={report.get('bundle_link_hash_matches')}",
    )
    add_check(
        checks,
        "pretrade_checklist_bundle_link_session_date",
        pass_fail(str(report.get("bundle_link_session_date") or "") == session_date),
        f"bundle_link_session_date={report.get('bundle_link_session_date')} expected={session_date}",
    )


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def lock_is_clear_or_allowed(lock_report: dict[str, Any], allow_active_lock_pid: int) -> bool:
    if lock_report.get("decision") == "CLEAR":
        return True
    if allow_active_lock_pid <= 0 or lock_report.get("decision") != "ACTIVE_LOCK":
        return False
    metadata = lock_report.get("metadata", {}) if isinstance(lock_report.get("metadata"), dict) else {}
    try:
        lock_pid = int(metadata.get("pid", 0) or 0)
    except (TypeError, ValueError):
        lock_pid = 0
    return lock_pid == allow_active_lock_pid


def add_check(checks: list[dict[str, Any]], name: str, status: str, detail: str, *, required: bool = True) -> None:
    checks.append({"name": name, "status": status, "detail": detail, "required": bool(required)})


def pass_fail(value: bool) -> str:
    return "pass" if value else "fail"


def is_positive_integer(value: Any) -> bool:
    text = str(value or "")
    if not re.fullmatch(r"[0-9]+", text):
        return False
    return int(text) > 0


def nearest_existing_parent(path: Path) -> Path:
    current = path
    while not current.exists() and current.parent != current:
        current = current.parent
    return current


def parent_writable(path: Path) -> bool:
    parent = nearest_existing_parent(path.parent)
    return parent.exists() and os.access(parent, os.W_OK)


def summarize_items(items: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"name": str(item["name"]), "detail": str(item["detail"])} for item in items]


def next_actions(failed: list[dict[str, Any]], session_date: str) -> list[str]:
    names = {str(item["name"]) for item in failed}
    actions: list[str] = []
    if any(name.startswith("real_gate") for name in names):
        actions.append(
            "export FUTU_ACC_ID=... NUGGET_TQQQ_REAL_DAILY_ENABLED=1 "
            "NUGGET_ALLOW_REAL_TRADING=1 "
            "NUGGET_REAL_TRADING_CONFIRMATION=I_ACCEPT_REAL_TQQQ_TRADING"
        )
    if "broker_max_submit_orders_positive" in names:
        actions.append("export BROKER_MAX_SUBMIT_ORDERS=1")
    if "session_date_is_today_et" in names:
        actions.append("Use the current New York session date for REAL daily trading.")
    if "daily_lock_clear" in names:
        actions.append(f".venv/bin/python scripts/check_tqqq_real_daily_lock.py --session-date {session_date}")
    if "completed_run_guard" in names:
        actions.append("Review existing daily outputs. Set NUGGET_TQQQ_REAL_RERUN_ALLOWED=1 only for an intentional supervised rerun.")
    if "partial_outputs_guard" in names:
        actions.append("Archive or inspect existing partial daily outputs. Set NUGGET_TQQQ_REAL_PARTIAL_RERUN_ALLOWED=1 only for a supervised retry.")
    if any(name in names for name in ["live_deployment_artifact_exists", "live_model_bundle_exists"]):
        actions.append(".venv/bin/python scripts/check_tqqq_live_readiness.py --mode real --session-date ${SESSION_DATE}")
    if any(name.startswith("pretrade_checklist") for name in names):
        actions.append(".venv/bin/python scripts/run_tqqq_real_pretrade_checklist.py --session-date ${SESSION_DATE}")
    if not actions:
        actions.append(f"bash scripts/run_tqqq_daily_futu_real_trade.sh {session_date}")
    return dedupe([action.replace("${SESSION_DATE}", session_date) for action in actions])


def dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def render_markdown(preview: dict[str, Any]) -> str:
    lines = [
        "# TQQQ REAL Daily Launch Preview",
        "",
        f"- generated_at_utc: `{preview['generated_at_utc']}`",
        f"- session_date: `{preview['session_date']}`",
        f"- today_et: `{preview['today_et']}`",
        f"- decision: `{preview['decision']}`",
        f"- passed: `{preview['passed']}`",
        f"- daily_out_dir: `{preview['daily_out_dir']}`",
        "",
        "## Config",
        "",
    ]
    for key, value in preview["config"].items():
        lines.append(f"- {key}: `{value}`")
    if preview["blockers"]:
        lines.extend(["", "## Blockers", ""])
        for item in preview["blockers"]:
            lines.append(f"- `{item['name']}`: {item['detail']}")
    lines.extend(["", "## Next Actions", ""])
    for action in preview["next_actions"]:
        lines.append(f"- {action}")
    lines.extend(["", "## Checks", ""])
    for item in preview["checks"]:
        lines.append(f"- {item['status'].upper()} `{item['name']}`: {item['detail']}")
    lines.extend(["", "## Paths", ""])
    for key, value in preview["paths"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    preview = build_preview(args)
    out_dir = Path(preview["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"real_launch_preview_{preview['session_date']}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(preview, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(preview), encoding="utf-8")
    print(json.dumps({"preview": str(json_path), "report": str(md_path), "decision": preview["decision"]}, indent=2))
    return 0 if preview["decision"] == "READY_TO_LAUNCH" else 1


if __name__ == "__main__":
    raise SystemExit(main())
