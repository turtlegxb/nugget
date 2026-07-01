#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.check_tqqq_real_launchd_status import build_status as build_launchd_status
from scripts.manage_tqqq_real_launchd_agent import DEFAULT_AGENT_DIR, DEFAULT_ENV_FILE, DEFAULT_LABEL

NY_TZ = ZoneInfo("America/New_York")
DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_real_pretrade_checklist"
DEFAULT_READINESS_ROOT = ROOT_DIR / "data/live/tqqq_readiness"
DEFAULT_LAUNCH_PREVIEW_ROOT = ROOT_DIR / "data/live/tqqq_real_launch_preview"
DEFAULT_PRODUCTION_ROOT = ROOT_DIR / "data/live/tqqq_real_production_readiness"
DEFAULT_STATUS_ROOT = ROOT_DIR / "data/live/tqqq_real_daily_status"
DEFAULT_EVIDENCE_ROOT = ROOT_DIR / "data/live/tqqq_real_evidence_bundle"

Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def main() -> int:
    args = parse_args()
    checklist = build_checklist(args)
    out_dir = Path(checklist["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"real_pretrade_checklist_{checklist['session_date']}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    bundle_link_stem = f"real_pretrade_checklist_bundle_link_{checklist['session_date']}"
    bundle_link_json_path = out_dir / f"{bundle_link_stem}.json"
    bundle_link_md_path = out_dir / f"{bundle_link_stem}.md"
    checklist["artifact_paths"]["pretrade_checklist"] = str(json_path)
    checklist["artifact_paths"]["pretrade_checklist_report"] = str(md_path)
    checklist["artifact_paths"]["pretrade_checklist_bundle_link"] = str(bundle_link_json_path)
    checklist["artifact_paths"]["pretrade_checklist_bundle_link_report"] = str(bundle_link_md_path)
    attach_post_write_bundle_link_pointer(
        checklist,
        bundle_link_json_path=bundle_link_json_path,
        bundle_link_report_path=bundle_link_md_path,
    )
    json_path.write_text(json.dumps(checklist, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(checklist), encoding="utf-8")
    post_write_command = post_write_evidence_bundle_command(args, checklist, json_path)
    post_write_refresh = default_runner(post_write_command)
    bundle_link = build_post_write_bundle_link_report(
        checklist,
        checklist_json_path=json_path,
        checklist_report_path=md_path,
        proc=post_write_refresh,
        command=post_write_command,
    )
    bundle_link_json_path.write_text(json.dumps(bundle_link, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bundle_link_md_path.write_text(render_bundle_link_markdown(bundle_link), encoding="utf-8")
    final_refresh = default_runner(post_write_evidence_bundle_command(args, checklist, json_path))
    print(
        json.dumps(
            {
                "checklist": str(json_path),
                "report": str(md_path),
                "bundle_link": str(bundle_link_json_path),
                "decision": checklist["decision"],
                "bundle_link_hash_matches": bundle_link["hash_matches"],
                "post_write_evidence_bundle_returncode": int(post_write_refresh.returncode),
                "final_evidence_bundle_returncode": int(final_refresh.returncode),
            },
            indent=2,
        )
    )
    return 0 if checklist["decision"] in {"READY_FOR_BROKER_PREFLIGHT", "READY_FOR_REAL_DAILY_START", "DAY_COMPLETE"} else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the read-only local pretrade checklist for the TQQQ REAL daily workflow."
    )
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--readiness-root", type=Path, default=DEFAULT_READINESS_ROOT)
    parser.add_argument("--launch-preview-root", type=Path, default=DEFAULT_LAUNCH_PREVIEW_ROOT)
    parser.add_argument("--production-root", type=Path, default=DEFAULT_PRODUCTION_ROOT)
    parser.add_argument("--status-root", type=Path, default=DEFAULT_STATUS_ROOT)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    parser.add_argument("--launchd-label", default=DEFAULT_LABEL)
    parser.add_argument("--launchd-agent-dir", type=Path, default=DEFAULT_AGENT_DIR)
    parser.add_argument("--launchd-env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def build_checklist(args: argparse.Namespace, *, runner: Runner | None = None) -> dict[str, Any]:
    runner = runner or default_runner
    session_date = str(args.session_date)
    out_dir = resolve(args.out_dir, Path(args.out_root) / session_date)
    pretrade_root = resolve(args.out_root, DEFAULT_OUT_ROOT)
    readiness_root = resolve(args.readiness_root, DEFAULT_READINESS_ROOT)
    launch_preview_root = resolve(args.launch_preview_root, DEFAULT_LAUNCH_PREVIEW_ROOT)
    production_root = resolve(args.production_root, DEFAULT_PRODUCTION_ROOT)
    status_root = resolve(args.status_root, DEFAULT_STATUS_ROOT)
    evidence_root = resolve(args.evidence_root, DEFAULT_EVIDENCE_ROOT)
    launchd_env_file = resolve(getattr(args, "launchd_env_file", None), DEFAULT_ENV_FILE)

    artifacts = artifact_paths(
        session_date=session_date,
        readiness_root=readiness_root,
        launch_preview_root=launch_preview_root,
        production_root=production_root,
        status_root=status_root,
        evidence_root=evidence_root,
    )
    steps = [
        step_spec(
            "real_readiness",
            args.python,
            "scripts/check_tqqq_live_readiness.py",
            "--session-date",
            session_date,
            "--mode",
            "real",
            "--out-root",
            str(readiness_root),
            "--env-file",
            str(launchd_env_file),
            artifact=artifacts["readiness"],
        ),
        step_spec(
            "launch_preview",
            args.python,
            "scripts/preview_tqqq_real_daily_launch.py",
            "--session-date",
            session_date,
            "--out-root",
            str(launch_preview_root),
            "--readiness-root",
            str(readiness_root),
            "--pretrade-root",
            str(pretrade_root),
            "--launch-preview-root",
            str(launch_preview_root),
            "--production-root",
            str(production_root),
            "--status-root",
            str(status_root),
            "--evidence-root",
            str(evidence_root),
            "--env-file",
            str(launchd_env_file),
            "--skip-pretrade-checklist-gate",
            artifact=artifacts["launch_preview"],
        ),
        step_spec(
            "production_readiness",
            args.python,
            "scripts/audit_tqqq_real_production_readiness.py",
            "--session-date",
            session_date,
            "--out-root",
            str(production_root),
            "--readiness-report",
            str(artifacts["readiness"]),
            "--launchd-agent-dir",
            str(resolve(getattr(args, "launchd_agent_dir", None), DEFAULT_AGENT_DIR)),
            "--launchd-env-file",
            str(launchd_env_file),
            artifact=artifacts["production"],
        ),
        step_spec(
            "operator_status",
            args.python,
            "scripts/summarize_tqqq_real_daily_status.py",
            "--session-date",
            session_date,
            "--out-root",
            str(status_root),
            "--readiness-root",
            str(readiness_root),
            "--pretrade-root",
            str(pretrade_root),
            "--launch-preview-root",
            str(launch_preview_root),
            "--production-root",
            str(production_root),
            "--status-root",
            str(status_root),
            "--evidence-root",
            str(evidence_root),
            artifact=artifacts["status"],
        ),
        step_spec(
            "evidence_bundle",
            args.python,
            "scripts/archive_tqqq_real_daily_evidence_bundle.py",
            "--session-date",
            session_date,
            "--out-root",
            str(evidence_root),
            "--readiness-report",
            str(artifacts["readiness"]),
            "--launch-preview",
            str(artifacts["launch_preview"]),
            "--production-readiness",
            str(artifacts["production"]),
            "--operator-status",
            str(artifacts["status"]),
            artifact=artifacts["evidence"],
        ),
    ]
    results = [run_step(spec, runner=runner) for spec in steps]
    reports = {name: read_report(path) for name, path in artifacts.items()}
    launchd_env = build_launchd_env_summary(args)
    decision = choose_decision(reports)
    next_actions = checklist_next_actions(decision, reports, session_date, launchd_env=launchd_env)
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "decision": decision,
        "passed": decision in {"READY_FOR_BROKER_PREFLIGHT", "READY_FOR_REAL_DAILY_START", "DAY_COMPLETE"},
        "broker_calls_executed": False,
        "out_dir": str(out_dir),
        "artifact_paths": {name: str(path) for name, path in artifacts.items()},
        "reports": reports,
        "launchd_env": launchd_env,
        "steps": results,
        "blockers": checklist_blockers(reports, results),
        "next_actions": next_actions,
    }


def step_spec(name: str, *command: str, artifact: Path) -> dict[str, Any]:
    return {"name": name, "command": list(command), "artifact": artifact}


def post_write_evidence_bundle_command(args: argparse.Namespace, checklist: dict[str, Any], checklist_json_path: Path) -> list[str]:
    artifacts = checklist["artifact_paths"]
    evidence_path = Path(str(artifacts["evidence"]))
    evidence_root = evidence_path.parent.parent
    command = [
        str(args.python),
        "scripts/archive_tqqq_real_daily_evidence_bundle.py",
        "--session-date",
        str(checklist["session_date"]),
        "--out-root",
        str(evidence_root),
        "--readiness-report",
        str(artifacts["readiness"]),
        "--launch-preview",
        str(artifacts["launch_preview"]),
        "--pretrade-checklist",
        str(checklist_json_path),
    ]
    bundle_link = str(artifacts.get("pretrade_checklist_bundle_link", ""))
    if bundle_link:
        command.extend(["--pretrade-checklist-bundle-link", bundle_link])
    command.extend(
        [
            "--production-readiness",
            str(artifacts["production"]),
            "--operator-status",
            str(artifacts["status"]),
        ]
    )
    return command


def attach_post_write_bundle_link_pointer(
    checklist: dict[str, Any],
    *,
    bundle_link_json_path: Path,
    bundle_link_report_path: Path,
) -> None:
    checklist["post_write_bundle_link"] = {
        "path": str(bundle_link_json_path),
        "report_path": str(bundle_link_report_path),
        "hash_matches_field": "hash_matches",
        "hash_matches_source": str(bundle_link_json_path),
        "checklist_hash_frozen_before_sidecar": True,
    }


def run_step(spec: dict[str, Any], *, runner: Runner) -> dict[str, Any]:
    proc = runner(spec["command"])
    return {
        "name": spec["name"],
        "command": " ".join(spec["command"]),
        "returncode": int(proc.returncode),
        "artifact": str(spec["artifact"]),
        "artifact_exists": spec["artifact"].exists(),
        "stdout_tail": tail(proc.stdout),
        "stderr_tail": tail(proc.stderr),
    }


def default_runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(command), cwd=ROOT_DIR, text=True, capture_output=True)


def build_launchd_env_summary(args: argparse.Namespace) -> dict[str, Any]:
    report = build_launchd_status(
        argparse.Namespace(
            label=str(getattr(args, "launchd_label", DEFAULT_LABEL)),
            agent_dir=resolve(getattr(args, "launchd_agent_dir", None), DEFAULT_AGENT_DIR),
            env_file=resolve(getattr(args, "launchd_env_file", None), DEFAULT_ENV_FILE),
            expected_interval_seconds=300,
            require_installed=False,
            require_env_file=False,
            require_loaded=False,
            skip_launchctl=True,
        )
    )
    env_summary = report.get("env_gate_summary", {}) if isinstance(report.get("env_gate_summary"), dict) else {}
    return {
        "decision": report.get("decision"),
        "passed": report.get("passed"),
        "plist_state": report.get("plist_state"),
        "plist_path": report.get("plist_path"),
        "env_file": report.get("env_file"),
        "env_ready_for_real_launch": env_summary.get("ready_for_real_launch"),
        "env_file_state": env_summary.get("env_file_state"),
        "launchd_disabled": env_summary.get("launchd_disabled"),
        "failed_real_gates": env_summary.get("failed_real_gates", []),
        "failed_checks": report.get("failed_checks", []),
    }


def artifact_paths(
    *,
    session_date: str,
    readiness_root: Path,
    launch_preview_root: Path,
    production_root: Path,
    status_root: Path,
    evidence_root: Path,
) -> dict[str, Path]:
    return {
        "readiness": readiness_root / session_date / f"readiness_real_{session_date}.json",
        "launch_preview": launch_preview_root / session_date / f"real_launch_preview_{session_date}.json",
        "production": production_root / session_date / f"production_readiness_{session_date}.json",
        "status": status_root / session_date / f"real_daily_status_{session_date}.json",
        "evidence": evidence_root / session_date / f"real_evidence_bundle_{session_date}.json",
    }


def read_report(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    summary = payload.get("summary", {}) if isinstance(payload.get("summary"), dict) else {}
    return {
        "path": str(path),
        "exists": path.exists(),
        "schema_version": payload.get("schema_version"),
        "decision": payload.get("decision"),
        "passed": payload.get("passed"),
        "mode": payload.get("mode"),
        "status": payload.get("status"),
        "summary": summary,
        "blocker_count": len(payload.get("blockers", [])) if isinstance(payload.get("blockers"), list) else None,
        "missing_evidence_count": len(payload.get("missing_evidence", []))
        if isinstance(payload.get("missing_evidence"), list)
        else None,
        "failed_checks": payload.get("failed_checks", []) if isinstance(payload.get("failed_checks"), list) else [],
        "next_actions": payload.get("next_actions", []) if isinstance(payload.get("next_actions"), list) else [],
    }


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def choose_decision(reports: dict[str, dict[str, Any]]) -> str:
    status_decision = str(reports["status"].get("decision") or "")
    if status_decision == "DAY_COMPLETE":
        return "DAY_COMPLETE"
    if status_decision == "READY_TO_START_REAL_DAILY":
        return "READY_FOR_REAL_DAILY_START"
    readiness_ok = reports["readiness"].get("passed") is True
    preview_ready = reports["launch_preview"].get("decision") == "READY_TO_LAUNCH"
    if readiness_ok and preview_ready and status_decision == "PRE_OPEN_NEEDS_EVIDENCE":
        return "READY_FOR_BROKER_PREFLIGHT"
    if readiness_ok and preview_ready:
        return "PRETRADE_ATTENTION"
    return "PRETRADE_NO_GO"


def checklist_next_actions(
    decision: str,
    reports: dict[str, dict[str, Any]],
    session_date: str,
    *,
    launchd_env: dict[str, Any] | None = None,
) -> list[str]:
    launchd_env = launchd_env or {}
    if decision == "DAY_COMPLETE":
        return ["Review the completed daily evidence bundle and order blotter."]
    if decision == "READY_FOR_REAL_DAILY_START":
        return [real_daily_launch_action(launchd_env, session_date)]
    if decision == "READY_FOR_BROKER_PREFLIGHT":
        return [
            real_preflight_action(launchd_env, session_date),
            f".venv/bin/python scripts/audit_tqqq_real_daily_ops.py --session-date {session_date} --phase pre_open",
            f".venv/bin/python scripts/summarize_tqqq_real_daily_status.py --session-date {session_date}",
        ]
    actions: list[str] = []
    actions.extend(launchd_env_next_actions(launchd_env))
    status_actions = [safe_pretrade_action(str(action)) for action in reports["status"].get("next_actions", [])]
    actions.extend(action for action in status_actions if action)
    fallback_keys = () if actions else ("launch_preview", "readiness", "production", "evidence")
    for key in fallback_keys:
        actions.extend(safe_pretrade_action(str(action)) for action in reports[key].get("next_actions", []))
    actions = [action for action in actions if action]
    if not actions:
        actions.append(f".venv/bin/python scripts/run_tqqq_real_pretrade_checklist.py --session-date {session_date}")
    return dedupe(actions)


def launchd_env_has_real_gates(launchd_env: dict[str, Any]) -> bool:
    return (
        str(launchd_env.get("env_file_state") or "") == "ok"
        and not [str(item) for item in launchd_env.get("failed_real_gates", []) if str(item)]
    )


def source_prefix_for_launchd_env(launchd_env: dict[str, Any]) -> str:
    if not launchd_env_has_real_gates(launchd_env):
        return ""
    env_file = str(launchd_env.get("env_file") or DEFAULT_ENV_FILE)
    return f"set -a && source {shlex.quote(env_file)} && set +a && "


def real_preflight_action(launchd_env: dict[str, Any], session_date: str) -> str:
    prefix = source_prefix_for_launchd_env(launchd_env)
    if prefix:
        return f"{prefix}bash scripts/run_tqqq_futu_real_preflight.sh {session_date}"
    return f"export FUTU_ACC_ID=... && bash scripts/run_tqqq_futu_real_preflight.sh {session_date}"


def real_daily_launch_action(launchd_env: dict[str, Any], session_date: str) -> str:
    prefix = source_prefix_for_launchd_env(launchd_env)
    return f"{prefix}bash scripts/run_tqqq_daily_futu_real_trade.sh {session_date}"


def launchd_env_next_actions(launchd_env: dict[str, Any]) -> list[str]:
    env_file = str(launchd_env.get("env_file") or DEFAULT_ENV_FILE)
    actions: list[str] = []
    if str(launchd_env.get("env_file_state") or "") == "missing":
        actions.append(f".venv/bin/python scripts/manage_tqqq_real_launchd_agent.py bootstrap-env --env-file {env_file}")
        return actions

    failed_gates = [str(item) for item in launchd_env.get("failed_real_gates", []) if str(item)]
    if failed_gates:
        actions.append(f"Review {env_file} and set required REAL gates: {','.join(failed_gates)}")

    launchd_disabled = launchd_env.get("launchd_disabled", {})
    if isinstance(launchd_disabled, dict) and str(launchd_disabled.get("effective_value", "")) == "1":
        actions.append(
            f"Keep NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1 in {env_file} until REAL preflight and operator status are GO"
        )
    return actions


def safe_pretrade_action(action: str) -> str:
    if "run_tqqq_daily_futu_real_trade.sh" in action:
        return ""
    if "Run the guarded REAL daily launcher" in action:
        return ""
    return action


def checklist_blockers(reports: dict[str, dict[str, Any]], steps: list[dict[str, Any]]) -> list[dict[str, str]]:
    blockers: list[dict[str, str]] = []
    for step in steps:
        if int(step["returncode"]) != 0:
            blockers.append({"name": f"step:{step['name']}", "detail": f"returncode={step['returncode']}"})
    for name, report in reports.items():
        if not report.get("exists"):
            blockers.append({"name": f"report:{name}", "detail": "missing"})
            continue
        if report.get("decision") in {"NO_GO", "PRE_OPEN_NO_GO"} or report.get("passed") is False:
            blockers.append({"name": f"report:{name}", "detail": f"decision={report.get('decision')} passed={report.get('passed')}"})
        for failed in report.get("failed_checks", []):
            if not isinstance(failed, dict):
                continue
            check_name = str(failed.get("name") or "unknown")
            detail = str(failed.get("detail", ""))
            blockers.append({"name": f"report:{name}:failed_check:{check_name}", "detail": detail})
    return blockers


def tail(text: str, *, lines: int = 20) -> str:
    parts = (text or "").splitlines()
    return "\n".join(parts[-lines:])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_post_write_bundle_link_report(
    checklist: dict[str, Any],
    *,
    checklist_json_path: Path,
    checklist_report_path: Path,
    proc: subprocess.CompletedProcess[str],
    command: Sequence[str],
) -> dict[str, Any]:
    evidence_bundle_path = Path(str(checklist["artifact_paths"]["evidence"]))
    evidence_bundle = read_json(evidence_bundle_path)
    evidence = evidence_bundle.get("evidence", {}) if isinstance(evidence_bundle.get("evidence"), dict) else {}
    pretrade_item = evidence.get("pretrade_checklist", {}) if isinstance(evidence.get("pretrade_checklist"), dict) else {}
    indexed_sha = str(pretrade_item.get("sha256", ""))
    checklist_sha = sha256_file(checklist_json_path) if checklist_json_path.exists() else ""
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": str(checklist["session_date"]),
        "checklist_path": str(checklist_json_path),
        "checklist_report_path": str(checklist_report_path),
        "checklist_sha256": checklist_sha,
        "evidence_bundle_path": str(evidence_bundle_path),
        "evidence_bundle_exists": evidence_bundle_path.exists(),
        "evidence_bundle_decision": evidence_bundle.get("decision"),
        "evidence_bundle_generated_at_utc": evidence_bundle.get("generated_at_utc"),
        "indexed_pretrade_checklist_sha256": indexed_sha,
        "hash_matches": bool(checklist_sha and indexed_sha and checklist_sha == indexed_sha),
        "post_write_evidence_bundle_returncode": int(proc.returncode),
        "post_write_evidence_bundle_command": list(command),
        "stdout_tail": tail(proc.stdout),
        "stderr_tail": tail(proc.stderr),
    }


def dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def render_markdown(checklist: dict[str, Any]) -> str:
    lines = [
        "# TQQQ REAL Pretrade Checklist",
        "",
        f"- generated_at_utc: `{checklist['generated_at_utc']}`",
        f"- session_date: `{checklist['session_date']}`",
        f"- decision: `{checklist['decision']}`",
        f"- passed: `{checklist['passed']}`",
        f"- broker_calls_executed: `{checklist['broker_calls_executed']}`",
        "",
        "## Reports",
        "",
    ]
    for name, report in checklist["reports"].items():
        lines.append(
            f"- {name}: exists=`{report['exists']}` decision=`{report.get('decision')}` "
            f"passed=`{report.get('passed')}` path=`{report['path']}`"
        )
    launchd_env = checklist.get("launchd_env", {})
    lines.extend(
        [
            "",
            "## Launchd Env",
            "",
            f"- decision: `{launchd_env.get('decision')}`",
            f"- plist_state: `{launchd_env.get('plist_state')}`",
            f"- env_ready_for_real_launch: `{launchd_env.get('env_ready_for_real_launch')}`",
            f"- env_file_state: `{launchd_env.get('env_file_state')}`",
            f"- failed_real_gates: `{','.join(launchd_env.get('failed_real_gates', []))}`",
        ]
    )
    if checklist["blockers"]:
        lines.extend(["", "## Blockers", ""])
        for item in checklist["blockers"]:
            lines.append(f"- `{item['name']}`: {item['detail']}")
    bundle_link = checklist.get("post_write_bundle_link", {})
    if isinstance(bundle_link, dict) and bundle_link:
        lines.extend(
            [
                "",
                "## Bundle Link",
                "",
                f"- path: `{bundle_link.get('path')}`",
                f"- report_path: `{bundle_link.get('report_path')}`",
                f"- hash_matches_source: `{bundle_link.get('hash_matches_source')}`",
                f"- hash_matches_field: `{bundle_link.get('hash_matches_field')}`",
                f"- checklist_hash_frozen_before_sidecar: `{bundle_link.get('checklist_hash_frozen_before_sidecar')}`",
            ]
        )
    lines.extend(["", "## Next Actions", ""])
    for action in checklist["next_actions"]:
        lines.append(f"- {action}")
    lines.extend(["", "## Steps", ""])
    for step in checklist["steps"]:
        lines.append(
            f"- {step['name']}: returncode=`{step['returncode']}` "
            f"artifact_exists=`{step['artifact_exists']}` artifact=`{step.get('artifact', '')}`"
        )
    return "\n".join(lines) + "\n"


def render_bundle_link_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# TQQQ REAL Pretrade Checklist Bundle Link",
        "",
        f"- generated_at_utc: `{report['generated_at_utc']}`",
        f"- session_date: `{report['session_date']}`",
        f"- checklist_path: `{report['checklist_path']}`",
        f"- checklist_sha256: `{report['checklist_sha256']}`",
        f"- evidence_bundle_path: `{report['evidence_bundle_path']}`",
        f"- evidence_bundle_decision: `{report.get('evidence_bundle_decision')}`",
        f"- indexed_pretrade_checklist_sha256: `{report['indexed_pretrade_checklist_sha256']}`",
        f"- hash_matches: `{report['hash_matches']}`",
        f"- post_write_evidence_bundle_returncode: `{report['post_write_evidence_bundle_returncode']}`",
        "",
        "## Command",
        "",
        "```",
        " ".join(report["post_write_evidence_bundle_command"]),
        "```",
    ]
    if report.get("stderr_tail"):
        lines.extend(["", "## Stderr Tail", "", "```", str(report["stderr_tail"]), "```"])
    if report.get("stdout_tail"):
        lines.extend(["", "## Stdout Tail", "", "```", str(report["stdout_tail"]), "```"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
