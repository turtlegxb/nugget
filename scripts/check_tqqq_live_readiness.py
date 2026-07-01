#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import py_compile
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.check_tqqq_real_launchd_status import read_env_assignments

NY_TZ = ZoneInfo("America/New_York")
CURRENT_STRATEGY_DIR = (
    ROOT_DIR
    / "data/research/tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1"
)
DEFAULT_ARTIFACT = CURRENT_STRATEGY_DIR / "futu_live_deployment_artifact.json"
DEFAULT_MODEL_BUNDLE = CURRENT_STRATEGY_DIR / "futu_live_model_bundle.joblib"
DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_readiness"
DEFAULT_REAL_ENV_FILE = ROOT_DIR / "config/tqqq_real_launchd.env"
DEFAULT_LIVE_BRACKET = "pctclip:0.0088:0.0060:8:0.40:0.85:0.25:0.55"
REAL_CONFIRMATION_PHRASE = "I_ACCEPT_REAL_TQQQ_TRADING"
MIN_FUTU_API_VERSION = "10.4.6408"


PYTHON_SCRIPTS = [
    "scripts/run_tqqq_futu_sub_paper_trade.py",
    "scripts/build_tqqq_futu_live_deployment_artifact.py",
    "scripts/build_tqqq_futu_live_model_bundle.py",
    "scripts/write_tqqq_daily_manifest.py",
    "scripts/write_tqqq_daily_run_index.py",
    "scripts/preview_tqqq_real_daily_launch.py",
    "scripts/run_tqqq_real_pretrade_checklist.py",
    "scripts/check_tqqq_real_kill_switch.py",
    "scripts/check_tqqq_real_completed_run_guard.py",
    "scripts/check_tqqq_real_partial_outputs_guard.py",
    "scripts/audit_tqqq_real_daily_ops.py",
    "scripts/audit_tqqq_real_production_readiness.py",
    "scripts/summarize_tqqq_real_daily_status.py",
    "scripts/archive_tqqq_real_daily_evidence_bundle.py",
    "scripts/archive_tqqq_real_rerun_outputs.py",
    "scripts/write_tqqq_real_daily_exit_summary.py",
    "scripts/write_tqqq_real_refusal_report.py",
    "scripts/manage_tqqq_real_launchd_agent.py",
    "scripts/check_tqqq_real_launchd_status.py",
    "scripts/record_tqqq_real_launchd_tick_event.py",
    "scripts/check_tqqq_real_launchd_tick_events.py",
    "scripts/check_tqqq_us_market_session.py",
    "scripts/check_tqqq_real_env_file_permissions.py",
    "scripts/check_tqqq_real_daily_lock.py",
    "scripts/check_tqqq_futu_real_preflight_outputs.py",
    "scripts/check_tqqq_futu_broker_health_outputs.py",
    "scripts/check_tqqq_futu_real_emergency_stop_outputs.py",
    "scripts/check_tqqq_daily_live_outputs.py",
    "scripts/check_tqqq_daily_futu_sim_outputs.py",
    "scripts/run_tqqq_futu_sim_executor.py",
    "scripts/reconcile_tqqq_broker_vs_local_paper.py",
    "scripts/build_tqqq_real_order_blotter.py",
]

SHELL_SCRIPTS = [
    "scripts/run_tqqq_daily_live_paper.sh",
    "scripts/run_tqqq_daily_futu_sim_paper.sh",
    "scripts/run_tqqq_daily_futu_real_trade.sh",
    "scripts/run_tqqq_futu_real_preflight.sh",
    "scripts/run_tqqq_futu_real_health_snapshot.sh",
    "scripts/run_tqqq_futu_real_emergency_stop.sh",
    "scripts/run_tqqq_real_launchd_tick.sh",
]

MODEL_KEYS = [
    "fill_model",
    "win_model",
    "ev_model",
    "mfe_model",
    "mae_model",
    "feature_columns",
    "thresholds",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check pre-open readiness for the TQQQ live/SIM/REAL daily runners.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--mode", choices=("live", "sim", "real"), default="sim")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--live-deployment-artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--live-model-bundle", type=Path, default=DEFAULT_MODEL_BUNDLE)
    parser.add_argument("--live-bracket", default=DEFAULT_LIVE_BRACKET)
    parser.add_argument(
        "--env-file",
        type=Path,
        help="Optional REAL launchd env file. Values in the file override the current process env for REAL gates.",
    )
    parser.add_argument("--allow-non-today-readiness", action="store_true")
    parser.add_argument("--skip-syntax-check", action="store_true")
    return parser.parse_args()


def check(pass_: bool, detail: str) -> dict[str, Any]:
    return {"pass": bool(pass_), "detail": detail}


def failed_check_items(checks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"name": name, "detail": str(item.get("detail", ""))}
        for name, item in checks.items()
        if not bool(item.get("pass"))
    ]


def build_next_actions(args: argparse.Namespace, session_date: str, today_et: str, checks: dict[str, dict[str, Any]]) -> list[str]:
    failed_names = {name for name, item in checks.items() if not bool(item.get("pass"))}
    actions: list[str] = []

    real_gate_names = {
        "real_gate_daily_enabled",
        "real_gate_allow_trading",
        "real_gate_confirmation",
        "real_gate_acc_id",
    }
    if str(args.mode) == "real" and failed_names & real_gate_names:
        actions.append(
            "export FUTU_ACC_ID=... "
            "NUGGET_TQQQ_REAL_DAILY_ENABLED=1 "
            "NUGGET_ALLOW_REAL_TRADING=1 "
            f"NUGGET_REAL_TRADING_CONFIRMATION={REAL_CONFIRMATION_PHRASE}"
        )
        env_file = getattr(args, "env_file", None)
        if env_file:
            actions.append(f"Or edit {resolve_path(Path(env_file))} and rerun readiness with --env-file {resolve_path(Path(env_file))}.")

    if str(args.mode) == "real" and "broker_max_submit_orders_positive" in failed_names:
        actions.append("Set BROKER_MAX_SUBMIT_ORDERS to a positive integer before REAL launch.")

    if "session_date_is_today_et" in failed_names:
        actions.append(
            f"Use the America/New_York session date {today_et}, or rerun with --allow-non-today-readiness "
            "only for intentional historical troubleshooting."
        )

    if any(name.startswith("python_compile:") or name.startswith("shell_syntax:") for name in failed_names):
        actions.append("Fix syntax failures before any daily runner is allowed to start.")

    if {
        "deployment_artifact_exists",
        "deployment_artifact_parse",
        "model_bundle_exists",
        "model_bundle_load",
        "model_bundle_artifact_hash",
    } & failed_names:
        actions.append("Rebuild or restore the current deployment artifact/model bundle before launching.")

    if "futu_api_import_and_version" in failed_names:
        actions.append(f"Install or upgrade futu-api to at least {MIN_FUTU_API_VERSION}.")

    if "target_output_parent_writable" in failed_names:
        actions.append("Fix write permissions for the daily live output directory.")

    if not actions and failed_names:
        actions.append("Review failed_checks and fix each failed readiness check before launching.")

    return actions


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def compile_python(path: Path) -> tuple[bool, str]:
    try:
        py_compile.compile(str(path), doraise=True)
    except Exception as exc:
        return False, str(exc)
    return True, "ok"


def check_shell(path: Path) -> tuple[bool, str]:
    proc = subprocess.run(["bash", "-n", str(path)], cwd=ROOT_DIR, text=True, capture_output=True)
    if proc.returncode == 0:
        return True, "ok"
    detail = (proc.stderr or proc.stdout or "").strip()
    return False, detail or f"exit={proc.returncode}"


def version_tuple(value: str) -> tuple[int, ...]:
    parts = re.findall(r"\d+", str(value))
    return tuple(int(part) for part in parts[:4])


def check_futu_sdk() -> tuple[bool, str, str]:
    try:
        import futu
    except ImportError as exc:
        return False, f"import_error: {exc}", ""
    version = str(getattr(futu, "__version__", ""))
    if not version:
        return False, "missing __version__", version
    ok = version_tuple(version) >= version_tuple(MIN_FUTU_API_VERSION)
    return ok, f"version={version} min={MIN_FUTU_API_VERSION}", version


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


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

    path = resolve_path(env_file)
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


def positive_integer_or_default(value: Any, *, default: str) -> tuple[bool, str]:
    text = str(value if value not in {None, ""} else default)
    if not re.fullmatch(r"[0-9]+", text):
        return False, text
    return int(text) > 0, text


def load_model_bundle(path: Path) -> tuple[dict[str, Any], str]:
    try:
        import joblib
    except ImportError as exc:
        return {}, f"joblib_import_error: {exc}"
    try:
        value = joblib.load(path)
    except Exception as exc:
        return {}, f"joblib_load_error: {exc}"
    if not isinstance(value, dict):
        return {}, "bundle_not_dict"
    return value, "ok"


def nearest_existing_parent(path: Path) -> Path:
    current = path
    while not current.exists() and current.parent != current:
        current = current.parent
    return current


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    session_date = str(args.session_date)
    today_et = datetime.now(NY_TZ).date().isoformat()
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.out_root) / session_date
    artifact_path = Path(args.live_deployment_artifact)
    bundle_path = Path(args.live_model_bundle)
    env_file = getattr(args, "env_file", None)
    real_env, env_source = real_env_source(Path(env_file) if env_file else None)

    checks: dict[str, dict[str, Any]] = {}
    checks["repo_root_exists"] = check(ROOT_DIR.exists(), str(ROOT_DIR))
    futu_ok, futu_detail, futu_version = check_futu_sdk()
    checks["futu_api_import_and_version"] = check(futu_ok, futu_detail)

    if not args.skip_syntax_check:
        for rel in PYTHON_SCRIPTS:
            path = ROOT_DIR / rel
            exists = path.exists()
            checks[f"python_exists:{rel}"] = check(exists, str(path))
            if exists:
                ok, detail = compile_python(path)
                checks[f"python_compile:{rel}"] = check(ok, detail)
        for rel in SHELL_SCRIPTS:
            path = ROOT_DIR / rel
            exists = path.exists()
            checks[f"shell_exists:{rel}"] = check(exists, str(path))
            if exists:
                ok, detail = check_shell(path)
                checks[f"shell_syntax:{rel}"] = check(ok, detail)

    artifact = read_json(artifact_path)
    checks["deployment_artifact_exists"] = check(artifact_path.exists(), str(artifact_path))
    checks["deployment_artifact_parse"] = check(bool(artifact), str(artifact_path))
    if artifact:
        checks["deployment_artifact_profile"] = check(
            bool(artifact.get("profile_key")),
            str(artifact.get("profile_key", "")),
        )
        checks["deployment_artifact_exit"] = check(
            bool(artifact.get("exit_key")),
            str(artifact.get("exit_key", "")),
        )
        checks["deployment_artifact_features"] = check(
            bool(artifact.get("feature_columns")),
            f"feature_count={len(artifact.get('feature_columns', []))}",
        )
        checks["deployment_artifact_folds"] = check(
            bool(artifact.get("folds")),
            f"fold_count={len(artifact.get('folds', []))}",
        )

    checks["model_bundle_exists"] = check(bundle_path.exists(), str(bundle_path))
    bundle: dict[str, Any] = {}
    bundle_load_detail = "missing"
    if bundle_path.exists():
        bundle, bundle_load_detail = load_model_bundle(bundle_path)
    checks["model_bundle_load"] = check(bool(bundle), bundle_load_detail)

    artifact_hash = sha256_file(artifact_path) if artifact_path.exists() else ""
    if bundle:
        training = bundle.get("training") if isinstance(bundle.get("training"), dict) else {}
        checks["model_bundle_type"] = check(
            bundle.get("artifact_type") == "tqqq_futu_live_model_bundle",
            str(bundle.get("artifact_type", "")),
        )
        checks["model_bundle_artifact_hash"] = check(
            bool(artifact_hash) and bundle.get("deployment_artifact_sha256") == artifact_hash,
            f"bundle={bundle.get('deployment_artifact_sha256', '')} artifact={artifact_hash}",
        )
        checks["model_bundle_live_bracket"] = check(
            str(bundle.get("live_bracket", "")) == str(args.live_bracket),
            str(bundle.get("live_bracket", "")),
        )
        checks["model_bundle_training_payload"] = check(bool(training), f"keys={len(training)}")
        for key in MODEL_KEYS:
            checks[f"model_bundle_training_key:{key}"] = check(key in training, key)
        checks["model_bundle_feature_count"] = check(
            int(bundle.get("feature_count", 0) or 0) == len(training.get("feature_columns", []))
            and int(bundle.get("feature_count", 0) or 0) > 0,
            f"bundle={bundle.get('feature_count', 0)} training={len(training.get('feature_columns', []))}",
        )
        checks["model_bundle_training_rows"] = check(
            int(bundle.get("training_rows", 0) or 0) > 0 and int(bundle.get("filled_training_rows", 0) or 0) > 0,
            f"training={bundle.get('training_rows', 0)} filled={bundle.get('filled_training_rows', 0)}",
        )

    output_roots = {
        "live": ROOT_DIR / "data/live/tqqq_paper" / session_date,
        "sim": ROOT_DIR / "data/live/tqqq_futu_sim_paper" / session_date,
        "real": ROOT_DIR / "data/live/tqqq_futu_real_trade" / session_date,
    }
    target_out = output_roots[str(args.mode)]
    writable_parent = nearest_existing_parent(target_out.parent)
    checks["target_output_parent_writable"] = check(
        writable_parent.exists() and os.access(writable_parent, os.W_OK),
        str(writable_parent),
    )

    if args.mode == "real":
        if env_file:
            checks["real_env_file_exists"] = check(bool(env_source.get("exists")), str(env_source.get("env_file", "")))
            checks["real_env_file_parse"] = check(
                bool(env_source.get("parse_ok")),
                str(env_source.get("read_error") or f"warnings={env_source.get('parse_warning_count', 0)}"),
            )
        checks["session_date_is_today_et"] = check(
            bool(getattr(args, "allow_non_today_readiness", False)) or session_date == today_et,
            f"session_date={session_date} today_et={today_et}",
        )
        checks["real_gate_daily_enabled"] = check(
            real_env.get("NUGGET_TQQQ_REAL_DAILY_ENABLED") == "1",
            f"NUGGET_TQQQ_REAL_DAILY_ENABLED={real_env.get('NUGGET_TQQQ_REAL_DAILY_ENABLED', '')}",
        )
        checks["real_gate_allow_trading"] = check(
            real_env.get("NUGGET_ALLOW_REAL_TRADING") == "1",
            f"NUGGET_ALLOW_REAL_TRADING={real_env.get('NUGGET_ALLOW_REAL_TRADING', '')}",
        )
        checks["real_gate_confirmation"] = check(
            real_env.get("NUGGET_REAL_TRADING_CONFIRMATION") == REAL_CONFIRMATION_PHRASE,
            "set" if real_env.get("NUGGET_REAL_TRADING_CONFIRMATION") else "missing",
        )
        acc_id = real_env.get("FUTU_ACC_ID", "")
        checks["real_gate_acc_id"] = check(bool(acc_id and acc_id != "0"), f"FUTU_ACC_ID={'set' if acc_id else 'missing'}")
        broker_cap_ok, broker_cap = positive_integer_or_default(real_env.get("BROKER_MAX_SUBMIT_ORDERS"), default="1")
        checks["broker_max_submit_orders_positive"] = check(
            broker_cap_ok,
            f"BROKER_MAX_SUBMIT_ORDERS={broker_cap}",
        )

    failed_checks = failed_check_items(checks)
    next_actions = build_next_actions(args, session_date, today_et, checks)
    passed = not failed_checks
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "today_et": today_et,
        "mode": str(args.mode),
        "passed": passed,
        "out_dir": str(out_dir),
        "target_daily_out_dir": str(target_out),
        "deployment_artifact": str(artifact_path),
        "deployment_artifact_sha256": artifact_hash,
        "model_bundle": str(bundle_path),
        "futu_api_version": futu_version,
        "real_env_source": env_source,
        "summary": {
            "checks": len(checks),
            "failed_checks": len(failed_checks),
            "next_actions": len(next_actions),
        },
        "failed_checks": failed_checks,
        "next_actions": next_actions,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# TQQQ Daily Readiness Check",
        "",
        f"- generated_at_utc: `{report['generated_at_utc']}`",
        f"- session_date: `{report['session_date']}`",
        f"- today_et: `{report.get('today_et', '')}`",
        f"- mode: `{report['mode']}`",
        f"- passed: `{report['passed']}`",
        f"- target_daily_out_dir: `{report['target_daily_out_dir']}`",
        f"- deployment_artifact: `{report['deployment_artifact']}`",
        f"- model_bundle: `{report['model_bundle']}`",
        f"- futu_api_version: `{report.get('futu_api_version', '')}`",
        f"- failed_checks: `{report.get('summary', {}).get('failed_checks', 0)}`",
        "",
        "## Checks",
        "",
    ]
    for key, item in report["checks"].items():
        mark = "PASS" if item["pass"] else "FAIL"
        lines.append(f"- {mark} `{key}`: {item['detail']}")
    if report.get("next_actions"):
        lines.extend(["", "## Next Actions", ""])
        for action in report["next_actions"]:
            lines.append(f"- `{action}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    report = build_report(args)
    out_dir = Path(report["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"readiness_{report['mode']}_{report['session_date']}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
