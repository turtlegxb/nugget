#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
NY_TZ = ZoneInfo("America/New_York")
DEFAULT_REAL_ROOT = ROOT_DIR / "data/live/tqqq_futu_real_trade"
DEFAULT_READINESS_ROOT = ROOT_DIR / "data/live/tqqq_readiness"
DEFAULT_PREFLIGHT_ROOT = ROOT_DIR / "data/live/tqqq_real_preflight"
DEFAULT_HEALTH_ROOT = ROOT_DIR / "data/live/tqqq_real_health_snapshot"
DEFAULT_AUDIT_ROOT = ROOT_DIR / "data/live/tqqq_real_ops_audit"

PREFLIGHT_REQUIRED_CHECKS = [
    "real_preflight_mode",
    "real_account_selected",
    "accounts_seen",
    "positions_query_ok",
    "accinfo_query_ok",
    "no_tqqq_position",
    "no_tqqq_open_orders",
]

POST_RUN_REQUIRED_FILES = [
    "manifest",
    "run_log",
    "local_summary",
    "local_report",
    "local_state",
    "bars",
    "calc_logs",
    "events",
    "signals",
    "local_orders",
    "local_trades",
    "daily_check",
    "real_order_blotter_csv",
    "real_order_blotter_json",
    "broker_sync_events",
    "reconciliation_csv",
    "reconciliation_json",
    "reconciliation_md",
    "broker_summary",
    "broker_report",
    "broker_orders",
    "broker_positions",
    "broker_accinfo",
    "broker_submit_results",
    "broker_cancel_results",
    "broker_exit_decisions",
    "broker_exit_submit_results",
    "broker_ledger",
    "real_preflight_check",
]

POST_RUN_HASH_REQUIRED_FILES = [
    "manifest",
    "run_log",
    "calc_logs",
    "events",
    "signals",
    "local_orders",
    "local_trades",
    "daily_check",
    "real_order_blotter_csv",
    "real_order_blotter_json",
    "broker_sync_events",
    "reconciliation_csv",
    "reconciliation_json",
    "broker_summary",
    "broker_orders",
    "broker_positions",
    "broker_accinfo",
    "broker_submit_results",
    "broker_cancel_results",
    "broker_exit_decisions",
    "broker_exit_submit_results",
    "broker_ledger",
    "real_preflight_check",
]

POST_RUN_HEALTH_REQUIRED_CHECKS = [
    "broker_env_mode",
    "real_read_only_mode",
    "account_selected",
    "account_matches_expected",
    "positions_query_ok",
    "accinfo_query_ok",
    "exposure_snapshot_recorded",
    "no_non_strategy_tqqq_open_orders",
    "no_mutation_results",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit local evidence for one TQQQ REAL daily operation. This script is read-only and never connects to Futu."
    )
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--phase", choices=("pre_open", "post_run"), default="pre_open")
    parser.add_argument("--daily-out-dir", type=Path)
    parser.add_argument("--broker-dir", type=Path)
    parser.add_argument("--readiness-report", type=Path)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--daily-index", type=Path)
    parser.add_argument("--health-report", type=Path)
    parser.add_argument("--audit-out-dir", type=Path)
    parser.add_argument("--max-preflight-age-minutes", type=int, default=60)
    return parser.parse_args()


def resolve_path(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def read_json(path: Path) -> tuple[dict[str, Any], str]:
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


def add_check(
    checks: list[dict[str, Any]],
    name: str,
    status: str,
    detail: str,
    *,
    required: bool = True,
    evidence_path: Path | None = None,
) -> None:
    checks.append(
        {
            "name": name,
            "status": status,
            "required": bool(required),
            "detail": detail,
            "evidence_path": str(evidence_path) if evidence_path else "",
        }
    )


def pass_fail(value: bool) -> str:
    return "pass" if value else "fail"


def build_audit(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    phase = str(args.phase)
    daily_out_dir = resolve_path(args.daily_out_dir, DEFAULT_REAL_ROOT / session_date)
    broker_dir = resolve_path(args.broker_dir, daily_out_dir / "broker_real")
    readiness_report = resolve_path(
        args.readiness_report,
        DEFAULT_READINESS_ROOT / session_date / f"readiness_real_{session_date}.json",
    )
    default_preflight_report = (
        broker_dir / f"real_preflight_check_{session_date}.json"
        if phase == "post_run"
        else DEFAULT_PREFLIGHT_ROOT / session_date / f"real_preflight_check_{session_date}.json"
    )
    preflight_report = resolve_path(args.preflight_report, default_preflight_report)
    daily_index_path = resolve_path(
        args.daily_index,
        daily_out_dir / f"daily_run_index_{session_date}.json",
    )
    health_report = resolve_path(
        args.health_report,
        DEFAULT_HEALTH_ROOT / session_date / f"futu_real_broker_health_check_{session_date}.json",
    )
    audit_out_dir = resolve_path(args.audit_out_dir, DEFAULT_AUDIT_ROOT / session_date)

    checks: list[dict[str, Any]] = []
    readiness, readiness_state = read_json(readiness_report)
    preflight, preflight_state = read_json(preflight_report)
    daily_index, daily_index_state = read_json(daily_index_path)
    health, health_state = read_json(health_report)

    audit_readiness(session_date, readiness_report, readiness, readiness_state, checks)
    audit_preflight(
        session_date,
        preflight_report,
        preflight,
        preflight_state,
        checks,
        require_fresh=phase == "pre_open",
        max_age_minutes=int(getattr(args, "max_preflight_age_minutes", 60) or 60),
    )
    if phase == "post_run":
        audit_post_run(session_date, daily_index_path, daily_index, daily_index_state, checks)
        audit_health(session_date, health_report, health, health_state, preflight, daily_index, checks)
    else:
        add_check(
            checks,
            "post_run_index_not_required_pre_open",
            "pass" if daily_index_state == "ok" else "missing",
            daily_index_state,
            required=False,
            evidence_path=daily_index_path,
        )

    required_missing = [item for item in checks if item["required"] and item["status"] == "missing"]
    required_failed = [item for item in checks if item["required"] and item["status"] == "fail"]
    if required_failed:
        decision = "NO_GO"
    elif required_missing:
        decision = "NEEDS_EVIDENCE"
    else:
        decision = "GO"

    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "phase": phase,
        "decision": decision,
        "daily_out_dir": str(daily_out_dir),
        "broker_dir": str(broker_dir),
        "readiness_report": str(readiness_report),
        "preflight_report": str(preflight_report),
        "daily_index": str(daily_index_path),
        "health_report": str(health_report),
        "audit_out_dir": str(audit_out_dir),
        "summary": {
            "required_checks": int(sum(1 for item in checks if item["required"])),
            "required_passed": int(sum(1 for item in checks if item["required"] and item["status"] == "pass")),
            "missing_evidence": int(len(required_missing)),
            "failed_blockers": int(len(required_failed)),
        },
        "blockers": summarize_items(required_failed),
        "missing_evidence": summarize_items(required_missing),
        "next_actions": next_actions(phase, required_missing, required_failed, session_date),
        "checks": checks,
    }


def audit_readiness(
    session_date: str,
    path: Path,
    report: dict[str, Any],
    state: str,
    checks: list[dict[str, Any]],
) -> None:
    add_check(checks, "readiness_report_exists", "pass" if state == "ok" else "missing", state, evidence_path=path)
    if state != "ok":
        return
    add_check(
        checks,
        "readiness_session_date",
        pass_fail(str(report.get("session_date", "")) == session_date),
        str(report.get("session_date", "")),
        evidence_path=path,
    )
    add_check(
        checks,
        "readiness_mode_real",
        pass_fail(str(report.get("mode", "")) == "real"),
        str(report.get("mode", "")),
        evidence_path=path,
    )
    failed = failed_report_checks(report)
    add_check(
        checks,
        "readiness_passed",
        pass_fail(bool(report.get("passed")) and not failed),
        "failed_checks=" + ",".join(failed[:12]) if failed else str(report.get("passed")),
        evidence_path=path,
    )


def audit_preflight(
    session_date: str,
    path: Path,
    report: dict[str, Any],
    state: str,
    checks: list[dict[str, Any]],
    *,
    require_fresh: bool,
    max_age_minutes: int,
) -> None:
    add_check(checks, "preflight_report_exists", "pass" if state == "ok" else "missing", state, evidence_path=path)
    if state != "ok":
        return
    add_check(
        checks,
        "preflight_session_date",
        pass_fail(str(report.get("session_date", "")) == session_date),
        str(report.get("session_date", "")),
        evidence_path=path,
    )
    if require_fresh:
        generated_at = parse_datetime_utc(str(report.get("generated_at_utc", "")))
        if generated_at is None:
            add_check(
                checks,
                "preflight_fresh_for_pre_open",
                "fail",
                f"generated_at_utc={report.get('generated_at_utc', '')} max_age_minutes={max_age_minutes}",
                evidence_path=path,
            )
        else:
            age_seconds = (datetime.now(UTC) - generated_at).total_seconds()
            max_age_seconds = max(0, int(max_age_minutes)) * 60
            add_check(
                checks,
                "preflight_fresh_for_pre_open",
                pass_fail(-300 <= age_seconds <= max_age_seconds),
                f"age_seconds={int(age_seconds)} max_age_minutes={max_age_minutes}",
                evidence_path=path,
            )
    failed = failed_report_checks(report)
    add_check(
        checks,
        "preflight_passed",
        pass_fail(bool(report.get("passed")) and not failed),
        "failed_checks=" + ",".join(failed[:12]) if failed else str(report.get("passed")),
        evidence_path=path,
    )
    summary = report.get("summary", {}) if isinstance(report.get("summary"), dict) else {}
    account = summary.get("account", {}) if isinstance(summary.get("account"), dict) else {}
    add_check(
        checks,
        "preflight_account_id_present",
        pass_fail(to_int(account.get("acc_id", 0)) > 0),
        f"acc_id={account.get('acc_id', '')}",
        evidence_path=path,
    )
    check_payload = report.get("checks", {}) if isinstance(report.get("checks"), dict) else {}
    for name in PREFLIGHT_REQUIRED_CHECKS:
        payload = check_payload.get(name, {})
        if not isinstance(payload, dict):
            add_check(checks, f"preflight_check:{name}", "missing", "missing", evidence_path=path)
            continue
        add_check(
            checks,
            f"preflight_check:{name}",
            pass_fail(bool(payload.get("pass"))),
            str(payload.get("detail", "")),
            evidence_path=path,
        )


def audit_post_run(
    session_date: str,
    path: Path,
    index: dict[str, Any],
    state: str,
    checks: list[dict[str, Any]],
) -> None:
    add_check(checks, "daily_index_exists", "pass" if state == "ok" else "missing", state, evidence_path=path)
    if state != "ok":
        return
    add_check(
        checks,
        "daily_index_session_date",
        pass_fail(str(index.get("session_date", "")) == session_date),
        str(index.get("session_date", "")),
        evidence_path=path,
    )
    add_check(
        checks,
        "daily_index_mode_real",
        pass_fail(str(index.get("mode", "")) == "real"),
        str(index.get("mode", "")),
        evidence_path=path,
    )
    add_check(
        checks,
        "daily_index_status_pass",
        pass_fail(str(index.get("status", "")) == "PASS"),
        str(index.get("status", "")),
        evidence_path=path,
    )
    add_check(
        checks,
        "daily_check_passed",
        pass_fail(bool(index.get("daily_check_passed"))),
        str(index.get("daily_check_passed")),
        evidence_path=path,
    )
    failed_checks = index.get("failed_checks", [])
    add_check(
        checks,
        "daily_failed_checks_empty",
        pass_fail(isinstance(failed_checks, list) and len(failed_checks) == 0),
        f"count={len(failed_checks) if isinstance(failed_checks, list) else 'invalid'}",
        evidence_path=path,
    )
    failed_index_checks = index.get("failed_index_checks", [])
    add_check(
        checks,
        "daily_index_failed_index_checks_empty",
        pass_fail(isinstance(failed_index_checks, list) and len(failed_index_checks) == 0),
        f"count={len(failed_index_checks) if isinstance(failed_index_checks, list) else 'invalid'}",
        evidence_path=path,
    )
    add_check(
        checks,
        "daily_manifest_mode_matches",
        pass_fail(bool(index.get("manifest_mode_matches"))),
        str(index.get("manifest_mode_matches")),
        evidence_path=path,
    )
    add_check(
        checks,
        "daily_manifest_date_matches",
        pass_fail(bool(index.get("manifest_date_matches"))),
        str(index.get("manifest_date_matches")),
        evidence_path=path,
    )
    broker_summary = index.get("broker_summary", {}) if isinstance(index.get("broker_summary"), dict) else {}
    add_check(
        checks,
        "daily_broker_real_mutation_mode",
        pass_fail(
            str(broker_summary.get("trd_env", "")).upper() == "REAL"
            and not bool(broker_summary.get("real_preflight"))
            and bool(broker_summary.get("real_mutation_enabled"))
        ),
        (
            f"trd_env={broker_summary.get('trd_env', '')} "
            f"real_preflight={broker_summary.get('real_preflight', '')} "
            f"real_mutation_enabled={broker_summary.get('real_mutation_enabled', '')}"
        ),
        evidence_path=path,
    )
    counts = index.get("counts", {}) if isinstance(index.get("counts"), dict) else {}
    add_check(
        checks,
        "daily_calc_logs_nonempty",
        pass_fail(to_int(counts.get("calc_log_rows", 0)) > 0),
        str(counts.get("calc_log_rows", 0)),
        evidence_path=path,
    )
    add_check(
        checks,
        "daily_broker_sync_events_nonempty",
        pass_fail(to_int(counts.get("broker_sync_event_rows", 0)) > 0),
        str(counts.get("broker_sync_event_rows", 0)),
        evidence_path=path,
    )
    files = index.get("files", {}) if isinstance(index.get("files"), dict) else {}
    for name in POST_RUN_REQUIRED_FILES:
        payload = files.get(name, {})
        if not isinstance(payload, dict):
            add_check(checks, f"daily_file:{name}", "missing", "missing", evidence_path=path)
            continue
        exists = bool(payload.get("exists"))
        size = to_int(payload.get("size_bytes", 0))
        add_check(
            checks,
            f"daily_file:{name}",
            pass_fail(exists and size >= 0),
            f"exists={exists} size={size} path={payload.get('path', '')}",
            evidence_path=Path(str(payload.get("path", ""))) if payload.get("path") else path,
        )
        if name in POST_RUN_HASH_REQUIRED_FILES:
            sha256 = str(payload.get("sha256", ""))
            add_check(
                checks,
                f"daily_file_hash:{name}",
                pass_fail(exists and len(sha256) == 64),
                f"sha256={sha256}",
                evidence_path=Path(str(payload.get("path", ""))) if payload.get("path") else path,
            )


def audit_health(
    session_date: str,
    path: Path,
    report: dict[str, Any],
    state: str,
    preflight: dict[str, Any],
    daily_index: dict[str, Any],
    checks: list[dict[str, Any]],
) -> None:
    add_check(checks, "health_report_exists", "pass" if state == "ok" else "missing", state, evidence_path=path)
    if state != "ok":
        return
    add_check(
        checks,
        "health_session_date",
        pass_fail(str(report.get("session_date", "")) == session_date),
        str(report.get("session_date", "")),
        evidence_path=path,
    )
    add_check(
        checks,
        "health_broker_prefix_real",
        pass_fail(str(report.get("broker_prefix", "")) == "futu_real"),
        str(report.get("broker_prefix", "")),
        evidence_path=path,
    )
    failed = failed_report_checks(report)
    add_check(
        checks,
        "health_passed",
        pass_fail(bool(report.get("passed")) and not failed),
        "failed_checks=" + ",".join(failed[:12]) if failed else str(report.get("passed")),
        evidence_path=path,
    )
    check_payload = report.get("checks", {}) if isinstance(report.get("checks"), dict) else {}
    for name in POST_RUN_HEALTH_REQUIRED_CHECKS:
        payload = check_payload.get(name, {})
        if not isinstance(payload, dict):
            add_check(checks, f"health_check:{name}", "missing", "missing", evidence_path=path)
            continue
        add_check(
            checks,
            f"health_check:{name}",
            pass_fail(bool(payload.get("pass"))),
            str(payload.get("detail", "")),
            evidence_path=path,
        )
    health_acc_id = account_id(report.get("summary", {}))
    preflight_acc_id = account_id(preflight.get("summary", {}))
    broker_summary = daily_index.get("broker_summary", {}) if isinstance(daily_index.get("broker_summary"), dict) else {}
    daily_broker_acc_id = account_id(broker_summary)
    add_check(
        checks,
        "health_account_matches_preflight",
        pass_fail(health_acc_id > 0 and preflight_acc_id > 0 and health_acc_id == preflight_acc_id),
        f"health_acc_id={health_acc_id} preflight_acc_id={preflight_acc_id}",
        evidence_path=path,
    )
    add_check(
        checks,
        "health_account_matches_daily_broker",
        pass_fail(health_acc_id > 0 and daily_broker_acc_id > 0 and health_acc_id == daily_broker_acc_id),
        f"health_acc_id={health_acc_id} broker_acc_id={daily_broker_acc_id}",
        evidence_path=path,
    )


def failed_report_checks(report: dict[str, Any]) -> list[str]:
    checks = report.get("checks", {})
    if not isinstance(checks, dict):
        return []
    failed: list[str] = []
    for name, payload in checks.items():
        if isinstance(payload, dict) and not bool(payload.get("pass")):
            failed.append(str(name))
    return failed


def to_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def parse_datetime_utc(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def account_id(summary: Any) -> int:
    if not isinstance(summary, dict):
        return 0
    account = summary.get("account", {}) if isinstance(summary.get("account"), dict) else {}
    try:
        return int(account.get("acc_id", 0) or 0)
    except (TypeError, ValueError):
        return 0


def summarize_items(items: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "name": str(item["name"]),
            "detail": str(item["detail"]),
            "evidence_path": str(item.get("evidence_path", "")),
        }
        for item in items
    ]


def next_actions(
    phase: str,
    missing: list[dict[str, Any]],
    failed: list[dict[str, Any]],
    session_date: str,
) -> list[str]:
    actions: list[str] = []
    names = {str(item["name"]) for item in missing + failed}
    if any(name.startswith("readiness_") for name in names):
        actions.append(f".venv/bin/python scripts/check_tqqq_live_readiness.py --mode real --session-date {session_date}")
    if any(name.startswith("preflight_") for name in names):
        actions.append(f"export FUTU_ACC_ID=... && bash scripts/run_tqqq_futu_real_preflight.sh {session_date}")
    if "preflight_check:no_tqqq_position" in names:
        actions.append("Clear or explicitly handle existing US.TQQQ position before starting REAL daily automation.")
    if "preflight_check:no_tqqq_open_orders" in names:
        actions.append("Cancel or explicitly handle existing US.TQQQ open orders before starting REAL daily automation.")
    if any(name.startswith("health_") for name in names):
        actions.append(
            f"export FUTU_ACC_ID=... NUGGET_TQQQ_REAL_HEALTH_SNAPSHOT=1 && "
            f"bash scripts/run_tqqq_futu_real_health_snapshot.sh {session_date}"
        )
    if phase == "post_run" and any(name.startswith("daily_") for name in names):
        actions.append("Inspect daily_run_index and daily_futu_real_check, then rerun reconciliation/checker after fixing missing outputs.")
    if not actions:
        actions.append("No required action from this audit.")
    return actions


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# TQQQ REAL Daily Ops Audit",
        "",
        f"- generated_at_utc: `{audit['generated_at_utc']}`",
        f"- session_date: `{audit['session_date']}`",
        f"- phase: `{audit['phase']}`",
        f"- decision: `{audit['decision']}`",
        f"- daily_out_dir: `{audit['daily_out_dir']}`",
        f"- broker_dir: `{audit['broker_dir']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in audit["summary"].items():
        lines.append(f"- {key}: `{value}`")
    if audit["blockers"]:
        lines.extend(["", "## Blockers", ""])
        for item in audit["blockers"]:
            lines.append(f"- `{item['name']}`: {item['detail']}")
    if audit["missing_evidence"]:
        lines.extend(["", "## Missing Evidence", ""])
        for item in audit["missing_evidence"]:
            lines.append(f"- `{item['name']}`: {item['detail']}")
    lines.extend(["", "## Next Actions", ""])
    for action in audit["next_actions"]:
        lines.append(f"- {action}")
    lines.extend(["", "## Checks", ""])
    for item in audit["checks"]:
        mark = item["status"].upper()
        req = "required" if item["required"] else "optional"
        lines.append(f"- {mark} `{item['name']}` ({req}): {item['detail']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    audit = build_audit(args)
    out_dir = Path(audit["audit_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"real_ops_audit_{audit['phase']}_{audit['session_date']}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({"audit": str(json_path), "report": str(md_path), "decision": audit["decision"]}, indent=2))
    if audit["decision"] == "GO":
        return 0
    return 1 if audit["decision"] == "NO_GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
