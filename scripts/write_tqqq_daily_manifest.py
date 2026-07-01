from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from scripts.tqqq_live_config import broker_remark_prefix_from_env, normalize_broker_remark_prefix
except ModuleNotFoundError:  # pragma: no cover - direct script execution path.
    from tqqq_live_config import broker_remark_prefix_from_env, normalize_broker_remark_prefix  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a reproducible manifest for one TQQQ daily run.")
    parser.add_argument("--mode", choices=("live", "sim", "real"), required=True)
    parser.add_argument("--session-date", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--broker-dir", type=Path)
    parser.add_argument("--run-log", type=Path, required=True)
    parser.add_argument("--candidate-orders", type=Path, required=True)
    parser.add_argument("--live-deployment-artifact", type=Path, required=True)
    parser.add_argument("--live-model-bundle", type=Path, required=True)
    parser.add_argument("--live-feature-parity-report", type=Path)
    parser.add_argument("--quote-session", required=True)
    parser.add_argument("--bootstrap-bars", type=int, required=True)
    parser.add_argument("--duration-seconds", type=int, required=True)
    parser.add_argument("--max-orders", type=int, required=True)
    parser.add_argument("--broker-poll-seconds", type=float)
    parser.add_argument("--broker-order-session")
    parser.add_argument("--broker-max-submit-orders", type=int)
    parser.add_argument("--broker-order-remark-prefix", default=broker_remark_prefix_from_env())
    parser.add_argument("--broker-sync-events", type=Path)
    parser.add_argument("--futu-acc-id-set", action="store_true")
    parser.add_argument("--readiness-root", type=Path)
    parser.add_argument("--pretrade-root", type=Path)
    parser.add_argument("--launch-preview-root", type=Path)
    parser.add_argument("--launch-refusal-root", type=Path)
    parser.add_argument("--preflight-root", type=Path)
    parser.add_argument("--health-root", type=Path)
    parser.add_argument("--ops-audit-root", type=Path)
    parser.add_argument("--production-root", type=Path)
    parser.add_argument("--status-root", type=Path)
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--rerun-archive-root", type=Path)
    parser.add_argument("--launchd-out-root", type=Path)
    parser.add_argument("--launchd-rendered-agent-dir", type=Path)
    parser.add_argument("--launchd-installed-agent-dir", type=Path)
    parser.add_argument("--launchd-env-file", type=Path)
    parser.add_argument("--kill-switch-path", type=Path)
    parser.add_argument("--max-broker-sync-failures", type=int)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_info(path: Path) -> dict[str, Any]:
    exists = path.exists()
    return {
        "path": str(path),
        "exists": exists,
        "size_bytes": int(path.stat().st_size) if exists else 0,
        "sha256": sha256_file(path) if exists and path.is_file() else "",
    }


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def futu_version() -> str:
    try:
        import futu
    except ImportError:
        return ""
    return str(getattr(futu, "__version__", ""))


def model_bundle_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        import joblib
    except ImportError:
        return {"load_error": "joblib_import_error"}
    try:
        bundle = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - manifest should retain diagnostics.
        return {"load_error": str(exc)}
    if not isinstance(bundle, dict):
        return {"load_error": "bundle_not_dict"}
    keys = [
        "artifact_type",
        "version",
        "session_date",
        "strategy_label",
        "paper_policy",
        "deployment_artifact_sha256",
        "live_bracket",
        "artifact_fold",
        "artifact_profile_key",
        "artifact_exit_key",
        "training_rows",
        "filled_training_rows",
        "feature_count",
        "threshold_source",
        "first_session",
        "last_session",
    ]
    return {key: bundle.get(key) for key in keys if key in bundle}


def artifact_summary(path: Path) -> dict[str, Any]:
    artifact = read_json(path)
    if not artifact:
        return {}
    soft = artifact.get("soft_throttle", {}) if isinstance(artifact.get("soft_throttle", {}), dict) else {}
    return {
        "strategy_id": artifact.get("strategy_id", ""),
        "profile_key": artifact.get("profile_key", ""),
        "exit_key": artifact.get("exit_key", ""),
        "feature_count": len(artifact.get("feature_columns", [])),
        "fold_count": len(artifact.get("folds", [])),
        "soft_enabled": soft.get("enabled", ""),
        "soft_key": soft.get("key", ""),
        "soft_feature": soft.get("feature", artifact.get("soft_feature", "")),
        "soft_quantile": soft.get("quantile", artifact.get("soft_quantile", "")),
        "soft_low_scale": soft.get("low_scale", artifact.get("soft_low_scale", "")),
    }


def expected_outputs(args: argparse.Namespace) -> dict[str, str]:
    date_key = str(args.session_date)
    out = {
        "summary": str(args.out_dir / f"paper_summary_{date_key}.json"),
        "report": str(args.out_dir / f"paper_report_{date_key}.md"),
        "state": str(args.out_dir / f"paper_state_{date_key}.json"),
        "bars": str(args.out_dir / f"futu_sub_1m_bars_{date_key}.csv"),
        "calc_logs": str(args.out_dir / f"calc_logs_{date_key}.jsonl"),
        "events": str(args.out_dir / f"paper_events_{date_key}.jsonl"),
        "signals": str(args.out_dir / f"live_signal_candidates_{date_key}.csv"),
        "orders": str(args.out_dir / f"paper_orders_{date_key}.csv"),
        "trades": str(args.out_dir / f"paper_trades_{date_key}.csv"),
        "run_log": str(args.run_log),
        "manifest": str(args.out_dir / f"daily_run_manifest_{date_key}.json"),
        "manifest_report": str(args.out_dir / f"daily_run_manifest_{date_key}.md"),
    }
    if args.broker_dir:
        prefix = "futu_real" if args.mode == "real" else "futu_sim"
        out.update(
            {
                "broker_summary": str(args.broker_dir / f"{prefix}_summary_{date_key}.json"),
                "broker_orders": str(args.broker_dir / f"{prefix}_broker_orders_{date_key}.csv"),
                "broker_positions": str(args.broker_dir / f"{prefix}_positions_{date_key}.csv"),
                "broker_accinfo": str(args.broker_dir / f"{prefix}_accinfo_{date_key}.csv"),
                "broker_submit_results": str(args.broker_dir / f"{prefix}_submit_results_{date_key}.csv"),
                "broker_cancel_results": str(args.broker_dir / f"{prefix}_cancel_results_{date_key}.csv"),
                "broker_exit_decisions": str(args.broker_dir / f"{prefix}_exit_decisions_{date_key}.csv"),
                "broker_exit_submit_results": str(args.broker_dir / f"{prefix}_exit_submit_results_{date_key}.csv"),
                "broker_ledger": str(args.broker_dir / f"{prefix}_local_ledger.csv"),
                "broker_sync_events": str(args.broker_sync_events or args.out_dir / f"broker_sync_events_{date_key}.jsonl"),
                "reconciliation": str(args.out_dir / f"broker_local_reconciliation_{date_key}.csv"),
            }
        )
        if args.mode == "real":
            out["real_preflight_check"] = str(args.broker_dir / f"real_preflight_check_{date_key}.json")
    return out


def optional_path(path: Path | None) -> str:
    return str(path) if path is not None else ""


def runtime_paths(args: argparse.Namespace) -> dict[str, str]:
    keys = [
        "readiness_root",
        "pretrade_root",
        "launch_preview_root",
        "launch_refusal_root",
        "preflight_root",
        "health_root",
        "ops_audit_root",
        "production_root",
        "status_root",
        "evidence_root",
        "rerun_archive_root",
        "launchd_out_root",
        "launchd_rendered_agent_dir",
        "launchd_installed_agent_dir",
        "launchd_env_file",
        "kill_switch_path",
    ]
    return {key: optional_path(getattr(args, key, None)) for key in keys}


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": str(args.session_date),
        "mode": str(args.mode),
        "cwd": str(Path.cwd()),
        "futu_api_version": futu_version(),
        "config": {
            "quote_session": args.quote_session,
            "bootstrap_bars": int(args.bootstrap_bars),
            "duration_seconds": int(args.duration_seconds),
            "max_orders": int(args.max_orders),
            "broker_poll_seconds": args.broker_poll_seconds,
            "broker_order_session": args.broker_order_session,
            "broker_max_submit_orders": args.broker_max_submit_orders,
            "broker_order_remark_prefix": normalize_broker_remark_prefix(args.broker_order_remark_prefix),
            "futu_acc_id_set": bool(args.futu_acc_id_set),
            "max_broker_sync_failures": getattr(args, "max_broker_sync_failures", None),
        },
        "runtime_paths": runtime_paths(args),
        "env": {
            "FUTU_OPEND_HOST": os.environ.get("FUTU_OPEND_HOST", "127.0.0.1"),
            "FUTU_OPEND_PORT": os.environ.get("FUTU_OPEND_PORT", "11111"),
            "REBUILD_LIVE_MODEL_BUNDLE": os.environ.get("REBUILD_LIVE_MODEL_BUNDLE", "0"),
            "NUGGET_TQQQ_REAL_DAILY_ENABLED": os.environ.get("NUGGET_TQQQ_REAL_DAILY_ENABLED", ""),
            "NUGGET_ALLOW_REAL_TRADING": os.environ.get("NUGGET_ALLOW_REAL_TRADING", ""),
            "NUGGET_REAL_TRADING_CONFIRMATION_SET": bool(os.environ.get("NUGGET_REAL_TRADING_CONFIRMATION", "")),
        },
        "inputs": {
            "candidate_orders": file_info(args.candidate_orders),
            "live_deployment_artifact": file_info(args.live_deployment_artifact),
            "live_model_bundle": file_info(args.live_model_bundle),
            "live_feature_parity_report": file_info(getattr(args, "live_feature_parity_report", None))
            if getattr(args, "live_feature_parity_report", None)
            else {},
            "run_log": file_info(args.run_log),
        },
        "deployment_artifact_summary": artifact_summary(args.live_deployment_artifact),
        "model_bundle_summary": model_bundle_summary(args.live_model_bundle),
        "expected_outputs": expected_outputs(args),
    }


def render_markdown(manifest: dict[str, Any]) -> str:
    lines = [
        "# TQQQ Daily Run Manifest",
        "",
        f"- generated_at_utc: `{manifest['generated_at_utc']}`",
        f"- session_date: `{manifest['session_date']}`",
        f"- mode: `{manifest['mode']}`",
        f"- futu_api_version: `{manifest.get('futu_api_version', '')}`",
        "",
        "## Config",
        "",
    ]
    for key, value in manifest["config"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Runtime Paths", ""])
    for key, value in manifest.get("runtime_paths", {}).items():
        if value:
            lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Inputs", ""])
    for key, info in manifest["inputs"].items():
        if isinstance(info, dict):
            lines.append(f"- {key}: `{info.get('path', '')}` exists=`{info.get('exists', '')}` sha256=`{info.get('sha256', '')}`")
    lines.extend(["", "## Expected Outputs", ""])
    for key, value in manifest["expected_outputs"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args)
    json_path = args.out_dir / f"daily_run_manifest_{args.session_date}.json"
    md_path = args.out_dir / f"daily_run_manifest_{args.session_date}.md"
    json_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(manifest), encoding="utf-8")
    print(json.dumps({"manifest": str(json_path), "report": str(md_path)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
