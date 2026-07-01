from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from zoneinfo import ZoneInfo

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.archive_tqqq_real_daily_evidence_bundle import (
    ORDER_RECORD_REQUIRED_CSV_COLUMNS,
    ORDER_RECORD_REQUIRED_VALUE_COLUMNS,
    READY_CALC_AUDIT_FIELDS,
    calc_log_summary,
    csv_columns,
    manifest_summary,
    missing_required_csv_columns,
    missing_required_csv_values,
    paths_equivalent,
)


NY_TZ = ZoneInfo("America/New_York")
DEFAULT_HEALTH_ROOT = ROOT_DIR / "data/live/tqqq_real_health_snapshot"
DEFAULT_OPS_AUDIT_ROOT = ROOT_DIR / "data/live/tqqq_real_ops_audit"
DEFAULT_PRODUCTION_ROOT = ROOT_DIR / "data/live/tqqq_real_production_readiness"
DEFAULT_OPERATOR_STATUS_ROOT = ROOT_DIR / "data/live/tqqq_real_daily_status"
DEFAULT_RERUN_ARCHIVE_ROOT = ROOT_DIR / "data/live/tqqq_real_rerun_archives"
REAL_MUTATION_RECORD_KEYS = (
    "broker_submit_results",
    "broker_cancel_results",
    "broker_exit_submit_results",
    "broker_ledger",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a one-page index for a TQQQ daily live/SIM/REAL run directory.")
    parser.add_argument("--mode", choices=("live", "sim", "real"), required=True)
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--broker-dir", type=Path)
    parser.add_argument("--broker-prefix", choices=("futu_sim", "futu_real"))
    parser.add_argument("--health-dir", type=Path)
    parser.add_argument("--ops-audit-root", type=Path, default=DEFAULT_OPS_AUDIT_ROOT)
    parser.add_argument("--production-root", type=Path, default=DEFAULT_PRODUCTION_ROOT)
    parser.add_argument("--operator-status-root", type=Path, default=DEFAULT_OPERATOR_STATUS_ROOT)
    parser.add_argument("--rerun-archive-root", type=Path, default=DEFAULT_RERUN_ARCHIVE_ROOT)
    return parser.parse_args()


def resolve(path: Path | None, default: Path) -> Path:
    value = path or default
    return value if value.is_absolute() else ROOT_DIR / value


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def csv_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        return int(len(pd.read_csv(path)))
    except Exception:
        return 0


def jsonl_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        with path.open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return 0


def file_info(path: Path) -> dict[str, Any]:
    exists = path.exists()
    is_file = exists and path.is_file()
    return {
        "path": str(path),
        "exists": exists,
        "is_file": is_file,
        "size_bytes": int(path.stat().st_size) if exists else 0,
        "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, UTC).replace(microsecond=0).isoformat()
        if exists
        else "",
        "sha256": sha256_file(path) if is_file else "",
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_failed_checks(report: dict[str, Any], limit: int = 20) -> list[dict[str, str]]:
    checks = report.get("checks", {})
    if not isinstance(checks, dict):
        return []
    failed: list[dict[str, str]] = []
    for name, payload in checks.items():
        if not isinstance(payload, dict):
            continue
        if bool(payload.get("pass")):
            continue
        failed.append({"check": str(name), "detail": str(payload.get("detail", ""))})
    return failed[:limit]


def add_index_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"check": name, "pass": bool(passed), "status": "pass" if passed else "fail", "detail": detail})


def failed_index_checks(checks: list[dict[str, Any]], limit: int = 20) -> list[dict[str, str]]:
    failed: list[dict[str, str]] = []
    for item in checks:
        if bool(item.get("pass")):
            continue
        failed.append({"check": str(item.get("check", "")), "detail": str(item.get("detail", ""))})
    return failed[:limit]


def broker_paths(out_dir: Path, broker_dir: Path | None, broker_prefix: str | None, session_date: str) -> dict[str, Path]:
    if not broker_prefix:
        return {}
    actual_broker_dir = broker_dir or out_dir / ("broker_real" if broker_prefix == "futu_real" else "broker_sim")
    return {
        "broker_summary": actual_broker_dir / f"{broker_prefix}_summary_{session_date}.json",
        "broker_report": actual_broker_dir / f"{broker_prefix}_report_{session_date}.md",
        "broker_orders": actual_broker_dir / f"{broker_prefix}_broker_orders_{session_date}.csv",
        "broker_positions": actual_broker_dir / f"{broker_prefix}_positions_{session_date}.csv",
        "broker_accinfo": actual_broker_dir / f"{broker_prefix}_accinfo_{session_date}.csv",
        "broker_submit_results": actual_broker_dir / f"{broker_prefix}_submit_results_{session_date}.csv",
        "broker_cancel_results": actual_broker_dir / f"{broker_prefix}_cancel_results_{session_date}.csv",
        "broker_exit_decisions": actual_broker_dir / f"{broker_prefix}_exit_decisions_{session_date}.csv",
        "broker_exit_submit_results": actual_broker_dir / f"{broker_prefix}_exit_submit_results_{session_date}.csv",
        "broker_ledger": actual_broker_dir / f"{broker_prefix}_local_ledger.csv",
    }


def build_index(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    out_dir = Path(args.out_dir)
    mode = str(args.mode)
    broker_prefix = args.broker_prefix or ("futu_real" if mode == "real" else "futu_sim" if mode == "sim" else None)
    daily_check_name = {
        "live": f"daily_check_{session_date}.json",
        "sim": f"daily_futu_sim_check_{session_date}.json",
        "real": f"daily_futu_real_check_{session_date}.json",
    }[mode]
    paths: dict[str, Path] = {
        "manifest": out_dir / f"daily_run_manifest_{session_date}.json",
        "local_summary": out_dir / f"paper_summary_{session_date}.json",
        "local_report": out_dir / f"paper_report_{session_date}.md",
        "local_state": out_dir / f"paper_state_{session_date}.json",
        "bars": out_dir / f"futu_sub_1m_bars_{session_date}.csv",
        "calc_logs": out_dir / f"calc_logs_{session_date}.jsonl",
        "events": out_dir / f"paper_events_{session_date}.jsonl",
        "signals": out_dir / f"live_signal_candidates_{session_date}.csv",
        "local_orders": out_dir / f"paper_orders_{session_date}.csv",
        "local_trades": out_dir / f"paper_trades_{session_date}.csv",
        "daily_check": out_dir / daily_check_name,
    }
    if mode in {"sim", "real"}:
        paths.update(
            {
                "broker_sync_events": out_dir / f"broker_sync_events_{session_date}.jsonl",
                "reconciliation_csv": out_dir / f"broker_local_reconciliation_{session_date}.csv",
                "reconciliation_json": out_dir / f"broker_local_reconciliation_{session_date}.json",
                "reconciliation_md": out_dir / f"broker_local_reconciliation_{session_date}.md",
            }
        )
        paths.update(broker_paths(out_dir, args.broker_dir, broker_prefix, session_date))
        if mode == "real":
            broker_dir = args.broker_dir or out_dir / "broker_real"
            paths["real_preflight_check"] = broker_dir / f"real_preflight_check_{session_date}.json"
            paths["real_order_blotter_csv"] = out_dir / f"real_order_blotter_{session_date}.csv"
            paths["real_order_blotter_json"] = out_dir / f"real_order_blotter_{session_date}.json"
            paths["real_order_blotter_md"] = out_dir / f"real_order_blotter_{session_date}.md"
            paths.update(real_final_paths(args, out_dir, session_date))
            rerun_manifest = latest_rerun_archive_manifest(
                resolve(getattr(args, "rerun_archive_root", None), DEFAULT_RERUN_ARCHIVE_ROOT),
                session_date,
            )
            if rerun_manifest is not None:
                paths["rerun_archive_manifest"] = rerun_manifest

    manifest = read_json(paths["manifest"])
    run_log_path = manifest_run_log_path(manifest) or latest_run_log_path(out_dir, session_date)
    if run_log_path is not None:
        paths["run_log"] = run_log_path
    local_summary = read_json(paths["local_summary"])
    daily_check = read_json(paths["daily_check"])
    broker_summary = read_json(paths["broker_summary"]) if "broker_summary" in paths else {}
    reconciliation = read_json(paths["reconciliation_json"]) if "reconciliation_json" in paths else {}

    expected_mode = {"live": "live", "sim": "sim", "real": "real"}[mode]
    status = "PASS" if bool(daily_check.get("passed")) else "FAIL"
    if not paths["daily_check"].exists():
        status = "MISSING_CHECK"
    elif not daily_check:
        status = "UNREADABLE_CHECK"

    counts = {
        "bars_rows": csv_rows(paths["bars"]),
        "calc_log_rows": jsonl_rows(paths["calc_logs"]),
        "event_rows": jsonl_rows(paths["events"]),
        "signal_rows": csv_rows(paths["signals"]),
        "local_order_rows": csv_rows(paths["local_orders"]),
        "local_trade_rows": csv_rows(paths["local_trades"]),
    }
    if mode in {"sim", "real"}:
        counts.update(
            {
                "broker_sync_event_rows": jsonl_rows(paths["broker_sync_events"]),
                "reconciliation_rows": csv_rows(paths["reconciliation_csv"]),
                "broker_order_rows": csv_rows(paths["broker_orders"]),
                "broker_submit_rows": csv_rows(paths["broker_submit_results"]),
                "broker_cancel_rows": csv_rows(paths["broker_cancel_results"]),
                "broker_exit_decision_rows": csv_rows(paths["broker_exit_decisions"]),
                "broker_exit_submit_rows": csv_rows(paths["broker_exit_submit_results"]),
                "broker_ledger_rows": csv_rows(paths["broker_ledger"]),
            }
        )
        if mode == "real":
            counts["real_order_blotter_rows"] = csv_rows(paths["real_order_blotter_csv"])
            rerun_archive = read_json(paths["rerun_archive_manifest"]) if "rerun_archive_manifest" in paths else {}
            counts["rerun_archive_entries"] = len(rerun_archive.get("entries", [])) if isinstance(rerun_archive.get("entries"), list) else 0

    files = {name: file_info(path) for name, path in paths.items()}
    index_evidence: dict[str, Any] = {}
    index_checks: list[dict[str, Any]] = []
    if mode == "real":
        index_evidence = build_real_index_evidence(paths, manifest, session_date)
        index_checks = list(index_evidence.get("checks", [])) if isinstance(index_evidence.get("checks"), list) else []
        if status == "PASS" and failed_index_checks(index_checks, limit=1):
            status = "FAIL"
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "mode": mode,
        "status": status,
        "out_dir": str(out_dir),
        "manifest_mode": manifest.get("mode", ""),
        "manifest_session_date": manifest.get("session_date", ""),
        "manifest_mode_matches": str(manifest.get("mode", "")) == expected_mode,
        "manifest_date_matches": str(manifest.get("session_date", "")) == session_date,
        "daily_check_passed": daily_check.get("passed", None),
        "failed_checks": json_failed_checks(daily_check),
        "index_checks": index_checks,
        "failed_index_checks": failed_index_checks(index_checks),
        "index_evidence": {key: value for key, value in index_evidence.items() if key != "checks"},
        "counts": counts,
        "local_summary": subset(
            local_summary,
            [
                "bars_seen",
                "live_signal_rows",
                "calc_log_events",
                "order_events",
                "closed_trades",
                "daily_net",
                "open_positions",
                "pending_orders",
            ],
        ),
        "broker_summary": subset(
            broker_summary,
            [
                "mode",
                "trd_env",
                "real_preflight",
                "real_mutation_enabled",
                "uses_futu_simulate_only",
                "plan_rows",
                "plan_eligible_rows",
                "broker_orders_total",
                "broker_strategy_orders",
                "submit_results",
                "cancel_results",
                "exit_submit_results",
                "account",
            ],
        ),
        "reconciliation_summary": reconciliation.get("summary", {}) if isinstance(reconciliation.get("summary"), dict) else {},
        "files": files,
    }


def build_real_index_evidence(paths: dict[str, Path], manifest: dict[str, Any], session_date: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    manifest_fields = manifest_summary(manifest, session_date) if manifest else {}
    add_index_check(
        checks,
        "index_manifest_mode_real",
        manifest_fields.get("mode") == "real",
        f"mode={manifest_fields.get('mode')}",
    )
    add_index_check(
        checks,
        "index_manifest_session_scoped",
        manifest_fields.get("session_date") == session_date,
        f"session_date={manifest_fields.get('session_date')} expected={session_date}",
    )

    calc_path = paths["calc_logs"]
    calc_summary = calc_log_summary(calc_path, session_date) if calc_path.exists() else {}
    add_index_check(checks, "index_calc_logs_present", calc_path.is_file(), str(calc_path))
    if calc_path.exists():
        add_index_check(
            checks,
            "index_calc_logs_parse_ok",
            calc_summary.get("parse_error_rows") == 0,
            f"parse_error_rows={calc_summary.get('parse_error_rows')}",
        )
        add_index_check(
            checks,
            "index_calc_logs_session_scoped",
            calc_summary.get("session_mismatch_rows") == 0,
            f"session_mismatch_rows={calc_summary.get('session_mismatch_rows')}",
        )
        ready_rows = int(calc_summary.get("live_signal_engine_ready_rows") or 0)
        add_index_check(checks, "index_calc_ready_present", ready_rows > 0, f"ready_events={ready_rows}")
        missing_ready_fields = calc_summary.get("latest_ready_missing_fields", READY_CALC_AUDIT_FIELDS)
        if not isinstance(missing_ready_fields, list):
            missing_ready_fields = READY_CALC_AUDIT_FIELDS
        add_index_check(
            checks,
            "index_calc_ready_audit_fields_present",
            not missing_ready_fields,
            ",".join(str(value) for value in missing_ready_fields),
        )
        add_index_check(
            checks,
            "index_calc_model_bundle_loaded",
            calc_summary.get("latest_ready_model_bundle_loaded") is True,
            f"model_bundle_loaded={calc_summary.get('latest_ready_model_bundle_loaded')}",
        )
        for check_name, calc_key, manifest_key in [
            (
                "index_calc_deployment_artifact_matches_manifest",
                "latest_ready_deployment_artifact",
                "live_deployment_artifact_path",
            ),
            ("index_calc_model_bundle_matches_manifest", "latest_ready_model_bundle", "live_model_bundle_path"),
        ]:
            calc_value = str(calc_summary.get(calc_key, "") or "")
            manifest_value = str(manifest_fields.get(manifest_key, "") or "")
            add_index_check(
                checks,
                check_name,
                paths_equivalent(calc_value, manifest_value),
                f"calc={calc_value} manifest={manifest_value}",
            )

    order_record_summary: dict[str, Any] = {}
    for key in REAL_MUTATION_RECORD_KEYS:
        path = paths[key]
        required_columns = ORDER_RECORD_REQUIRED_CSV_COLUMNS.get(key, [])
        required_value_columns = ORDER_RECORD_REQUIRED_VALUE_COLUMNS.get(key, [])
        summary: dict[str, Any] = {
            "path": str(path),
            "exists": path.is_file(),
            "missing_required_columns": required_columns,
            "missing_required_value_summary": {},
        }
        add_index_check(checks, f"index_order_record_file_present:{key}", path.is_file(), str(path))
        if path.is_file():
            columns = csv_columns(path)
            missing_columns = missing_required_csv_columns(columns, required_columns)
            value_summary = missing_required_csv_values(path, required_value_columns, session_date)
            summary.update(
                {
                    "columns": columns,
                    "missing_required_columns": missing_columns,
                    "missing_required_value_summary": value_summary,
                }
            )
            add_index_check(
                checks,
                f"index_order_record_columns_present:{key}",
                not missing_columns,
                ",".join(missing_columns),
            )
            add_index_check(
                checks,
                f"index_order_record_values_present:{key}",
                not value_summary.get("parse_error")
                and int(value_summary.get("rows_with_missing_required_values") or 0) == 0,
                json.dumps(value_summary, sort_keys=True),
            )
        order_record_summary[key] = summary

    return {
        "manifest_summary": manifest_fields,
        "calc_log_summary": calc_summary,
        "order_record_summary": order_record_summary,
        "checks": checks,
    }


def subset(value: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    if not value:
        return {}
    return {key: value.get(key) for key in keys if key in value}


def real_final_paths(args: argparse.Namespace, out_dir: Path, session_date: str) -> dict[str, Path]:
    health_dir = resolve(getattr(args, "health_dir", None), DEFAULT_HEALTH_ROOT / session_date)
    ops_root = resolve(getattr(args, "ops_audit_root", None), DEFAULT_OPS_AUDIT_ROOT)
    production_root = resolve(getattr(args, "production_root", None), DEFAULT_PRODUCTION_ROOT)
    operator_status_root = resolve(getattr(args, "operator_status_root", None), DEFAULT_OPERATOR_STATUS_ROOT)
    return {
        "health_check": health_dir / f"futu_real_broker_health_check_{session_date}.json",
        "health_check_report": health_dir / f"futu_real_broker_health_check_{session_date}.md",
        "health_summary": health_dir / f"futu_real_summary_{session_date}.json",
        "post_run_ops_audit": ops_root / session_date / f"real_ops_audit_post_run_{session_date}.json",
        "post_run_ops_audit_report": ops_root / session_date / f"real_ops_audit_post_run_{session_date}.md",
        "production_readiness": production_root / session_date / f"production_readiness_{session_date}.json",
        "production_readiness_report": production_root / session_date / f"production_readiness_{session_date}.md",
        "operator_status": operator_status_root / session_date / f"real_daily_status_{session_date}.json",
        "operator_status_report": operator_status_root / session_date / f"real_daily_status_{session_date}.md",
        "exit_summary": out_dir / f"real_daily_exit_summary_{session_date}.json",
        "exit_summary_report": out_dir / f"real_daily_exit_summary_{session_date}.md",
    }


def latest_rerun_archive_manifest(root: Path, session_date: str) -> Path | None:
    session_dir = root / session_date
    if not session_dir.exists():
        return None
    matches = [path for path in session_dir.glob(f"*/rerun_archive_manifest_{session_date}.json") if path.is_file()]
    if not matches:
        return None
    return max(matches, key=lambda path: (path.stat().st_mtime, str(path)))


def manifest_run_log_path(manifest: dict[str, Any]) -> Path | None:
    inputs = manifest.get("inputs", {}) if isinstance(manifest.get("inputs"), dict) else {}
    run_log = inputs.get("run_log", {}) if isinstance(inputs.get("run_log"), dict) else {}
    path = str(run_log.get("path", ""))
    if not path:
        expected = manifest.get("expected_outputs", {}) if isinstance(manifest.get("expected_outputs"), dict) else {}
        path = str(expected.get("run_log", ""))
    return Path(path) if path else None


def latest_run_log_path(out_dir: Path, session_date: str) -> Path | None:
    logs_dir = out_dir / "logs"
    if not logs_dir.exists():
        return None
    matches = [path for path in logs_dir.glob(f"*runner*{session_date}*.log") if path.is_file()]
    if not matches:
        return None
    return max(matches, key=lambda path: path.stat().st_mtime)


def render_markdown(index: dict[str, Any]) -> str:
    lines = [
        "# TQQQ Daily Run Index",
        "",
        f"- generated_at_utc: `{index['generated_at_utc']}`",
        f"- session_date: `{index['session_date']}`",
        f"- mode: `{index['mode']}`",
        f"- status: `{index['status']}`",
        f"- out_dir: `{index['out_dir']}`",
        f"- daily_check_passed: `{index['daily_check_passed']}`",
        f"- manifest_mode_matches: `{index['manifest_mode_matches']}`",
        f"- manifest_date_matches: `{index['manifest_date_matches']}`",
        "",
        "## Counts",
        "",
    ]
    for key, value in index["counts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Local Summary", ""])
    for key, value in index["local_summary"].items():
        lines.append(f"- {key}: `{value}`")
    if index.get("broker_summary"):
        lines.extend(["", "## Broker Summary", ""])
        for key, value in index["broker_summary"].items():
            lines.append(f"- {key}: `{value}`")
    if index["failed_checks"]:
        lines.extend(["", "## Failed Checks", ""])
        for item in index["failed_checks"]:
            lines.append(f"- `{item['check']}`: {item['detail']}")
    if index.get("index_evidence"):
        evidence = index["index_evidence"]
        lines.extend(["", "## Index Evidence", ""])
        manifest_fields = evidence.get("manifest_summary", {}) if isinstance(evidence.get("manifest_summary"), dict) else {}
        if manifest_fields:
            lines.append(f"- manifest_mode: `{manifest_fields.get('mode', '')}`")
            lines.append(f"- manifest_session_date: `{manifest_fields.get('session_date', '')}`")
            lines.append(f"- live_deployment_artifact: `{manifest_fields.get('live_deployment_artifact_path', '')}`")
            lines.append(f"- live_model_bundle: `{manifest_fields.get('live_model_bundle_path', '')}`")
        calc_summary = evidence.get("calc_log_summary", {}) if isinstance(evidence.get("calc_log_summary"), dict) else {}
        if calc_summary:
            lines.append(f"- calc_ready_events: `{calc_summary.get('live_signal_engine_ready_rows', '')}`")
            lines.append(f"- calc_parse_error_rows: `{calc_summary.get('parse_error_rows', '')}`")
            lines.append(f"- calc_session_mismatch_rows: `{calc_summary.get('session_mismatch_rows', '')}`")
            lines.append(f"- calc_model_bundle_loaded: `{calc_summary.get('latest_ready_model_bundle_loaded', '')}`")
        order_summary = (
            evidence.get("order_record_summary", {}) if isinstance(evidence.get("order_record_summary"), dict) else {}
        )
        for key, summary in order_summary.items():
            if not isinstance(summary, dict):
                continue
            missing_columns = summary.get("missing_required_columns", [])
            value_summary = summary.get("missing_required_value_summary", {})
            missing_value_rows = (
                value_summary.get("rows_with_missing_required_values", "")
                if isinstance(value_summary, dict)
                else ""
            )
            lines.append(
                f"- {key}: exists=`{summary.get('exists')}` missing_columns=`{missing_columns}` "
                f"missing_value_rows=`{missing_value_rows}`"
            )
    if index.get("failed_index_checks"):
        lines.extend(["", "## Failed Index Checks", ""])
        for item in index["failed_index_checks"]:
            lines.append(f"- `{item['check']}`: {item['detail']}")
    lines.extend(["", "## Files", ""])
    for key, info in index["files"].items():
        mark = "yes" if info["exists"] else "no"
        lines.append(
            f"- {key}: exists=`{mark}` size=`{info['size_bytes']}` "
            f"sha256=`{info.get('sha256', '')}` mtime_utc=`{info.get('mtime_utc', '')}` path=`{info['path']}`"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = build_index(args)
    json_path = args.out_dir / f"daily_run_index_{args.session_date}.json"
    md_path = args.out_dir / f"daily_run_index_{args.session_date}.md"
    json_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(index), encoding="utf-8")
    print(json.dumps({"index": str(json_path), "report": str(md_path), "status": index["status"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
