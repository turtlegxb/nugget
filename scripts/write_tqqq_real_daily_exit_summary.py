#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from scripts.tqqq_live_config import DEFAULT_BROKER_REMARK_PREFIX
except ModuleNotFoundError:  # pragma: no cover - direct script execution path.
    from tqqq_live_config import DEFAULT_BROKER_REMARK_PREFIX  # type: ignore

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
NY_TZ = ZoneInfo("America/New_York")
DEFAULT_DAILY_ROOT = ROOT_DIR / "data/live/tqqq_futu_real_trade"
DEFAULT_READINESS_ROOT = ROOT_DIR / "data/live/tqqq_readiness"
DEFAULT_HEALTH_ROOT = ROOT_DIR / "data/live/tqqq_real_health_snapshot"
DEFAULT_PREFLIGHT_ROOT = ROOT_DIR / "data/live/tqqq_real_preflight"
DEFAULT_OPS_AUDIT_ROOT = ROOT_DIR / "data/live/tqqq_real_ops_audit"
DEFAULT_PRODUCTION_AUDIT_ROOT = ROOT_DIR / "data/live/tqqq_real_production_readiness"
DEFAULT_OPERATOR_STATUS_ROOT = ROOT_DIR / "data/live/tqqq_real_daily_status"
DEFAULT_EVIDENCE_BUNDLE_ROOT = ROOT_DIR / "data/live/tqqq_real_evidence_bundle"
DEFAULT_LAUNCH_PREVIEW_ROOT = ROOT_DIR / "data/live/tqqq_real_launch_preview"

STATUS_ORDER = [
    ("launch_preview", "launch_preview_status", "REAL launch preview"),
    ("readiness", "readiness_status", "REAL readiness"),
    ("preflight", "preflight_status", "REAL read-only preflight"),
    ("preflight_checker", "preflight_check_status", "REAL preflight checker"),
    ("pre_open_ops_audit", "pre_open_ops_audit_status", "Pre-open ops audit"),
    ("deployment_artifact", "deployment_artifact_status", "Deployment artifact rebuild"),
    ("model_bundle", "model_bundle_status", "Live model bundle"),
    ("manifest", "manifest_status", "Daily manifest"),
    ("broker_sync", "broker_sync_status", "Broker sync"),
    ("live_runner", "live_status", "Live runner"),
    ("reconciliation", "reconciliation_status", "Broker/local reconciliation"),
    ("order_blotter", "order_blotter_status", "REAL order blotter"),
    ("daily_checker", "daily_check_status", "Daily REAL output checker"),
    ("health_snapshot", "health_status", "Post-run broker health snapshot"),
    ("health_checker", "health_check_status", "Post-run broker health checker"),
    ("ops_audit", "ops_audit_status", "Post-run ops audit"),
    ("production_audit", "production_audit_status", "Production readiness audit"),
    ("operator_status", "operator_status", "Operator status"),
    ("final_index", "final_index_status", "Final daily run index refresh"),
    ("final_evidence_bundle", "final_evidence_bundle_status", "Final evidence bundle refresh"),
]

NEXT_ACTIONS = {
    "launch_preview": [
        "Open real_launch_preview_YYYY-MM-DD.json and review blockers before creating any REAL outputs.",
        "Confirm REAL gates, lock state, completed-run guard, partial-output guard, and model paths.",
    ],
    "readiness": [
        "Open readiness_real_YYYY-MM-DD.json and review failed checks.",
        "Confirm REAL gates, New York session date, Futu SDK, scripts, deployment artifact, and model bundle.",
    ],
    "preflight": [
        "Inspect broker_real/futu_real_summary_YYYY-MM-DD.json and the launcher run log for the REAL preflight failure.",
        "Confirm OpenD, account id, permissions, and account query visibility before retrying.",
    ],
    "preflight_checker": [
        "Open real_preflight_check_YYYY-MM-DD.json and review failed checks.",
        "Confirm preflight was read-only REAL mode, account selected, and no TQQQ position/open orders blocked startup.",
    ],
    "pre_open_ops_audit": [
        "Open real_ops_audit_pre_open_YYYY-MM-DD.json and review blockers.",
        "Fix readiness or preflight evidence before allowing the live runner to start.",
    ],
    "deployment_artifact": [
        "Inspect the launcher run log around the deployment artifact rebuild.",
        "Rerun build_tqqq_futu_live_deployment_artifact.py only after confirming the strategy directory and source data are intact.",
    ],
    "model_bundle": [
        "Inspect the launcher run log and futu_live_model_bundle.joblib path.",
        "Rebuild the live model bundle for the current New York session before retrying REAL daily trading.",
    ],
    "manifest": [
        "Inspect daily_run_manifest_YYYY-MM-DD.json/md and the launcher run log.",
        "Confirm the artifact, model bundle, feature parity report, and run log paths exist before retrying.",
    ],
    "broker_sync": [
        "Inspect broker_sync_events_YYYY-MM-DD.jsonl for the first failed poll/abort event.",
        "Open broker_real/futu_real_summary_YYYY-MM-DD.json and broker order/position CSVs before retrying.",
        "Use the REAL health snapshot or emergency-stop script if order state is unclear.",
    ],
    "live_runner": [
        "Inspect logs/real_runner_YYYY-MM-DD_*.log around the live_runner_exit_status line.",
        "Check calc_logs, paper_orders, paper_trades and paper_state for the last completed local event.",
        "Do not rerun until partial outputs are archived or a supervised partial rerun is approved.",
    ],
    "reconciliation": [
        "Inspect broker_local_reconciliation_YYYY-MM-DD.json/md for local/broker mismatches.",
        "Compare local paper_orders/paper_trades with broker_real order and ledger files.",
    ],
    "order_blotter": [
        "Inspect real_order_blotter_YYYY-MM-DD.json/md and any unattributed mutation rows.",
        f"Confirm REAL broker submit/cancel/exit rows all carry {DEFAULT_BROKER_REMARK_PREFIX}:<exec_order_key> remarks.",
    ],
    "daily_checker": [
        "Open daily_futu_real_check_YYYY-MM-DD.json and review failed_checks.",
        "Fix missing or inconsistent daily outputs, then rerun the checker and daily index only.",
    ],
    "health_snapshot": [
        "Rerun the read-only REAL health snapshot after confirming OpenD/account connectivity.",
        "Confirm no manual broker state changed before comparing it to the daily run.",
    ],
    "health_checker": [
        "Open futu_real_broker_health_check_YYYY-MM-DD.json and review failed checks.",
        "Confirm the health snapshot account id matches preflight and daily broker summaries.",
    ],
    "ops_audit": [
        "Open real_ops_audit_post_run_YYYY-MM-DD.json and review blockers/actions.",
        "Resolve missing hashes, account mismatches, failed checker output, or order-record gaps.",
    ],
    "production_audit": [
        "Open production_readiness_YYYY-MM-DD.json and review blockers/missing_evidence.",
        "Distinguish missing REAL evidence from static code/doc readiness failures before retrying.",
    ],
    "operator_status": [
        "Open real_daily_status_YYYY-MM-DD.json and review decision, blockers, and incomplete checks.",
        "Use daily_run_index and post-run ops audit as the source of truth for output completeness.",
    ],
    "evidence_bundle": [
        "Open real_evidence_bundle_YYYY-MM-DD.json and review missing files or expectation failures.",
        "Regenerate the evidence bundle after the underlying daily artifacts are complete.",
    ],
    "final_index": [
        "Rerun write_tqqq_daily_run_index.py after confirming daily check, health, operator status, and exit summary files exist.",
        "Inspect daily_run_index_YYYY-MM-DD.json for missing final status artifacts or unreadable files.",
    ],
    "final_evidence_bundle": [
        "Rerun archive_tqqq_real_daily_evidence_bundle.py after daily index and exit summary are refreshed.",
        "Open real_evidence_bundle_YYYY-MM-DD.json and inspect missing_evidence/blockers.",
    ],
}

DIAGNOSTIC_SOURCES_BY_STAGE = {
    "launch_preview": ["launch_preview"],
    "readiness": ["readiness_report"],
    "preflight": ["broker_summary"],
    "preflight_checker": ["preflight_check"],
    "pre_open_ops_audit": ["pre_open_ops_audit"],
    "deployment_artifact": ["run_log"],
    "model_bundle": ["run_log"],
    "manifest": ["manifest", "run_log"],
    "broker_sync": ["broker_sync_events", "broker_summary"],
    "live_runner": ["run_log", "calc_logs"],
    "reconciliation": ["reconciliation"],
    "order_blotter": ["order_blotter"],
    "daily_checker": ["daily_check"],
    "health_snapshot": ["health_summary"],
    "health_checker": ["health_check"],
    "ops_audit": ["post_run_ops_audit"],
    "production_audit": ["production_audit"],
    "operator_status": ["operator_status"],
    "evidence_bundle": ["evidence_bundle"],
    "final_index": ["daily_index"],
    "final_evidence_bundle": ["evidence_bundle"],
}


def main() -> int:
    args = parse_args()
    summary = build_summary(args)
    out_dir = resolve(args.out_dir, DEFAULT_DAILY_ROOT / str(args.session_date))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"real_daily_exit_summary_{args.session_date}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    summary["outputs"] = {"json": str(json_path), "md": str(md_path)}
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps({"decision": summary["decision"], "json": str(json_path), "md": str(md_path)}, indent=2, sort_keys=True))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a root-cause oriented exit summary for one TQQQ REAL daily run.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--broker-dir", type=Path)
    parser.add_argument("--readiness-root", type=Path)
    parser.add_argument("--health-out-dir", type=Path)
    parser.add_argument("--preflight-out-dir", type=Path)
    parser.add_argument("--ops-audit-root", type=Path)
    parser.add_argument("--production-root", type=Path)
    parser.add_argument("--operator-status-root", type=Path)
    parser.add_argument("--evidence-bundle-root", type=Path)
    parser.add_argument("--launch-preview-root", type=Path)
    parser.add_argument("--run-log", type=Path)
    parser.add_argument("--launch-preview-status", type=int, default=0)
    parser.add_argument("--readiness-status", type=int, default=0)
    parser.add_argument("--preflight-status", type=int, default=0)
    parser.add_argument("--preflight-check-status", type=int, default=0)
    parser.add_argument("--pre-open-ops-audit-status", type=int, default=0)
    parser.add_argument("--deployment-artifact-status", type=int, default=0)
    parser.add_argument("--model-bundle-status", type=int, default=0)
    parser.add_argument("--manifest-status", type=int, default=0)
    parser.add_argument("--broker-sync-status", type=int, default=0)
    parser.add_argument("--live-status", type=int, default=0)
    parser.add_argument("--reconciliation-status", type=int, default=0)
    parser.add_argument("--order-blotter-status", type=int, default=0)
    parser.add_argument("--daily-check-status", type=int, default=0)
    parser.add_argument("--health-status", type=int, default=0)
    parser.add_argument("--health-check-status", type=int, default=0)
    parser.add_argument("--ops-audit-status", type=int, default=0)
    parser.add_argument("--production-audit-status", type=int, default=0)
    parser.add_argument("--operator-status", type=int, default=0)
    parser.add_argument("--evidence-bundle-status", type=int, default=0)
    parser.add_argument("--final-index-status", type=int, default=0)
    parser.add_argument("--final-evidence-bundle-status", type=int, default=0)
    return parser.parse_args()


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def build_summary(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    out_dir = resolve(args.out_dir, DEFAULT_DAILY_ROOT / session_date)
    broker_dir = resolve(args.broker_dir, out_dir / "broker_real")
    readiness_root = resolve(getattr(args, "readiness_root", None), DEFAULT_READINESS_ROOT)
    health_out_dir = resolve(args.health_out_dir, DEFAULT_HEALTH_ROOT / session_date)
    preflight_out_dir = resolve(args.preflight_out_dir, DEFAULT_PREFLIGHT_ROOT / session_date)
    ops_audit_root = resolve(getattr(args, "ops_audit_root", None), DEFAULT_OPS_AUDIT_ROOT)
    production_root = resolve(getattr(args, "production_root", None), DEFAULT_PRODUCTION_AUDIT_ROOT)
    operator_status_root = resolve(getattr(args, "operator_status_root", None), DEFAULT_OPERATOR_STATUS_ROOT)
    evidence_bundle_root = resolve(getattr(args, "evidence_bundle_root", None), DEFAULT_EVIDENCE_BUNDLE_ROOT)
    launch_preview_root = resolve(getattr(args, "launch_preview_root", None), DEFAULT_LAUNCH_PREVIEW_ROOT)
    statuses = status_items(args)
    first_failure = next((item for item in statuses if item["exit_status"] != 0), None)
    decision = "FAILED_EXIT" if first_failure else "CLEAN_EXIT"
    paths = output_paths(
        session_date,
        out_dir=out_dir,
        broker_dir=broker_dir,
        readiness_root=readiness_root,
        health_out_dir=health_out_dir,
        preflight_out_dir=preflight_out_dir,
        ops_audit_root=ops_audit_root,
        production_root=production_root,
        operator_status_root=operator_status_root,
        evidence_bundle_root=evidence_bundle_root,
        launch_preview_root=launch_preview_root,
        run_log=resolve(args.run_log, out_dir / "logs") if args.run_log else None,
    )
    failure_diagnostics = build_failure_diagnostics(first_failure, paths)
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "decision": decision,
        "first_failure": first_failure or {},
        "status_order": statuses,
        "status_summary": {item["name"]: item["exit_status"] for item in statuses},
        "failure_diagnostics": failure_diagnostics,
        "next_actions": NEXT_ACTIONS.get(first_failure["name"], []) if first_failure else [],
        "paths": {name: str(path) for name, path in paths.items()},
        "path_status": {name: file_info(path) for name, path in paths.items()},
    }


def status_items(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, attr, label in STATUS_ORDER:
        value = int(getattr(args, attr, 0) or 0)
        rows.append(
            {
                "name": name,
                "label": label,
                "exit_status": value,
                "passed": value == 0,
            }
        )
    return rows


def output_paths(
    session_date: str,
    *,
    out_dir: Path,
    broker_dir: Path,
    readiness_root: Path,
    health_out_dir: Path,
    preflight_out_dir: Path,
    ops_audit_root: Path,
    production_root: Path,
    operator_status_root: Path,
    evidence_bundle_root: Path,
    launch_preview_root: Path,
    run_log: Path | None,
) -> dict[str, Path]:
    return {
        "run_log": run_log or out_dir / "logs",
        "readiness_report": readiness_root / session_date / f"readiness_real_{session_date}.json",
        "manifest": out_dir / f"daily_run_manifest_{session_date}.json",
        "calc_logs": out_dir / f"calc_logs_{session_date}.jsonl",
        "local_orders": out_dir / f"paper_orders_{session_date}.csv",
        "local_trades": out_dir / f"paper_trades_{session_date}.csv",
        "broker_sync_events": out_dir / f"broker_sync_events_{session_date}.jsonl",
        "reconciliation": out_dir / f"broker_local_reconciliation_{session_date}.json",
        "order_blotter": out_dir / f"real_order_blotter_{session_date}.json",
        "daily_check": out_dir / f"daily_futu_real_check_{session_date}.json",
        "daily_index": out_dir / f"daily_run_index_{session_date}.json",
        "broker_summary": broker_dir / f"futu_real_summary_{session_date}.json",
        "broker_orders": broker_dir / f"futu_real_broker_orders_{session_date}.csv",
        "broker_submit_results": broker_dir / f"futu_real_submit_results_{session_date}.csv",
        "broker_cancel_results": broker_dir / f"futu_real_cancel_results_{session_date}.csv",
        "broker_exit_decisions": broker_dir / f"futu_real_exit_decisions_{session_date}.csv",
        "broker_exit_submit_results": broker_dir / f"futu_real_exit_submit_results_{session_date}.csv",
        "broker_ledger": broker_dir / "futu_real_local_ledger.csv",
        "preflight_check": preflight_out_dir / f"real_preflight_check_{session_date}.json",
        "health_check": health_out_dir / f"futu_real_broker_health_check_{session_date}.json",
        "health_summary": health_out_dir / f"futu_real_summary_{session_date}.json",
        "pre_open_ops_audit": ops_audit_root / session_date / f"real_ops_audit_pre_open_{session_date}.json",
        "post_run_ops_audit": ops_audit_root / session_date / f"real_ops_audit_post_run_{session_date}.json",
        "production_audit": production_root / session_date / f"production_readiness_{session_date}.json",
        "operator_status": operator_status_root / session_date / f"real_daily_status_{session_date}.json",
        "evidence_bundle": evidence_bundle_root / session_date / f"real_evidence_bundle_{session_date}.json",
        "launch_preview": launch_preview_root / session_date / f"real_launch_preview_{session_date}.json",
    }


def build_failure_diagnostics(first_failure: dict[str, Any] | None, paths: dict[str, Path]) -> list[dict[str, Any]]:
    if not first_failure:
        return []
    stage = str(first_failure.get("name", ""))
    diagnostics: list[dict[str, Any]] = []
    for source in DIAGNOSTIC_SOURCES_BY_STAGE.get(stage, []):
        path = paths.get(source)
        if path is None:
            continue
        if path.suffix == ".json":
            diagnostics.append(json_diagnostics(stage, source, path))
        elif path.suffix == ".jsonl":
            diagnostics.append(jsonl_diagnostics(stage, source, path))
        else:
            diagnostics.append(file_diagnostics(stage, source, path))
    return diagnostics


def json_diagnostics(stage: str, source: str, path: Path) -> dict[str, Any]:
    base = file_diagnostics(stage, source, path)
    payload = read_json_object(path)
    if payload is None:
        return base
    base.update(
        {
            "decision": payload.get("decision"),
            "passed": payload.get("passed"),
            "status": payload.get("status"),
            "summary": payload.get("summary", {}) if isinstance(payload.get("summary"), dict) else {},
            "failed_checks": extract_failed_checks(payload),
            "blockers": summarize_items(payload.get("blockers", [])),
            "missing_evidence": summarize_items(payload.get("missing_evidence", [])),
            "next_actions": [str(item) for item in payload.get("next_actions", [])[:8]]
            if isinstance(payload.get("next_actions"), list)
            else [],
        }
    )
    return base


def jsonl_diagnostics(stage: str, source: str, path: Path) -> dict[str, Any]:
    base = file_diagnostics(stage, source, path)
    if not path.exists() or not path.is_file():
        return base
    events: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                events.append(item)
    except Exception as exc:
        base["read_error"] = str(exc)
        return base
    failed = [
        item
        for item in events
        if str(item.get("status", "")).lower() == "failed" or nonzero_exit_status(item.get("exit_status"))
    ]
    base.update(
        {
            "summary": {"events": len(events), "failed_events": len(failed)},
            "last_event": compact_event(events[-1]) if events else {},
            "failed_events": [compact_event(item) for item in failed[:8]],
        }
    )
    return base


def file_diagnostics(stage: str, source: str, path: Path) -> dict[str, Any]:
    return {
        "stage": stage,
        "source": source,
        "path": str(path),
        "exists": path.exists(),
    }


def read_json_object(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def extract_failed_checks(payload: dict[str, Any]) -> list[dict[str, str]]:
    failed = summarize_items(payload.get("failed_checks", []))
    if failed:
        return failed
    checks = payload.get("checks")
    items: list[dict[str, str]] = []
    if isinstance(checks, list):
        for item in checks:
            if not isinstance(item, dict):
                continue
            status = str(item.get("status", ""))
            if status not in {"fail", "missing"}:
                continue
            items.append(normalize_item(item))
    elif isinstance(checks, dict):
        for name, item in checks.items():
            if not isinstance(item, dict):
                continue
            passed = item.get("pass")
            status = str(item.get("status", ""))
            if passed is True or status == "pass":
                continue
            normalized = normalize_item(item)
            normalized["name"] = str(name)
            items.append(normalized)
    return items[:8]


def summarize_items(value: Any, limit: int = 8) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    items: list[dict[str, str]] = []
    for item in value[:limit]:
        if isinstance(item, dict):
            items.append(normalize_item(item))
        else:
            items.append({"name": str(item), "detail": "", "status": "", "evidence_path": ""})
    return items


def normalize_item(item: dict[str, Any]) -> dict[str, str]:
    return {
        "name": str(item.get("name", item.get("check", ""))),
        "detail": str(item.get("detail", "")),
        "status": str(item.get("status", "")),
        "evidence_path": str(item.get("evidence_path", "")),
    }


def compact_event(item: dict[str, Any]) -> dict[str, str]:
    return {
        "time_utc": str(item.get("time_utc", "")),
        "label": str(item.get("label", "")),
        "status": str(item.get("status", "")),
        "exit_status": str(item.get("exit_status", "")),
        "detail": str(item.get("detail", "")),
    }


def nonzero_exit_status(value: Any) -> bool:
    try:
        return int(value or 0) != 0
    except Exception:
        return False


def file_info(path: Path) -> dict[str, Any]:
    exists = path.exists()
    info: dict[str, Any] = {"path": str(path), "exists": exists}
    if not exists:
        return info
    stat = path.stat()
    info["is_dir"] = path.is_dir()
    if path.is_dir():
        files = [child for child in path.rglob("*") if child.is_file()]
        info["file_count"] = int(len(files))
        info["size_bytes"] = int(sum(child.stat().st_size for child in files))
    else:
        info["size_bytes"] = int(stat.st_size)
    info["mtime_utc"] = datetime.fromtimestamp(stat.st_mtime, UTC).replace(microsecond=0).isoformat()
    return info


def render_markdown(summary: dict[str, Any]) -> str:
    first_failure = summary.get("first_failure") or {}
    lines = [
        "# TQQQ REAL Daily Exit Summary",
        "",
        f"- generated_at_utc: `{summary['generated_at_utc']}`",
        f"- session_date: `{summary['session_date']}`",
        f"- decision: `{summary['decision']}`",
        f"- first_failure: `{first_failure.get('name', '')}` exit_status=`{first_failure.get('exit_status', '')}`",
        "",
        "## Status Order",
        "",
    ]
    for item in summary["status_order"]:
        lines.append(f"- {item['name']}: exit_status=`{item['exit_status']}` passed=`{item['passed']}`")
    if summary.get("failure_diagnostics"):
        lines.extend(["", "## Failure Diagnostics", ""])
        for item in summary["failure_diagnostics"]:
            lines.append(
                f"- {item['source']}: exists=`{item['exists']}` decision=`{item.get('decision', '')}` "
                f"passed=`{item.get('passed', '')}` status=`{item.get('status', '')}` path=`{item['path']}`"
            )
            if item.get("summary"):
                summary_text = ", ".join(f"{key}={value}" for key, value in item["summary"].items())
                lines.append(f"  - summary: {summary_text}")
            for label in ("failed_checks", "blockers", "missing_evidence", "failed_events"):
                values = item.get(label, [])
                if values:
                    rendered = "; ".join(
                        f"{value.get('name') or value.get('label')} ({value.get('detail') or value.get('status')})"
                        for value in values
                    )
                    lines.append(f"  - {label}: {rendered}")
            if item.get("next_actions"):
                rendered_actions = "; ".join(str(action) for action in item["next_actions"])
                lines.append(f"  - next_actions: {rendered_actions}")
    if summary.get("next_actions"):
        lines.extend(["", "## Next Actions", ""])
        for action in summary["next_actions"]:
            lines.append(f"- {action}")
    lines.extend(["", "## Paths", ""])
    for name, path in summary["paths"].items():
        status = summary["path_status"].get(name, {})
        lines.append(f"- {name}: exists=`{status.get('exists')}` path=`{path}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
