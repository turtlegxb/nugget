from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_SCANNER_DIR = (
    ROOT_DIR
    / "data/research/tqqq_fastres_action_policy_beta_resid_t075_s025_h45_q027_20260629_v1"
)
DEFAULT_SCANNER_SUMMARY = DEFAULT_SCANNER_DIR / "limit_action_policy_ml_summary.json"
DEFAULT_WORKSHEET = (
    ROOT_DIR
    / "data/research/tqqq_q027_beta_resid_paper_watchlist_update_20260629_v1"
    / "execution_worksheet/active_execution_worksheet.csv"
)
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_DEPLOY_ARTIFACTS_DIR = ROOT_DIR / "data/research/tqqq_q027_deploy_artifacts_20260629_v1"
DEFAULT_CANDIDATE_SCORER_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_q027_deploy_candidate_score_smoke_20260629_v1"
    / "q027_deploy_candidate_score_summary.json"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_q027_deployment_readiness_audit_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit whether the current q0.27 TQQQ action-policy package is a deployable "
            "next-session signal generator or only a historical paper-watchlist/fill-log package."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--scanner-summary", type=Path, default=DEFAULT_SCANNER_SUMMARY)
    parser.add_argument("--worksheet", type=Path, default=DEFAULT_WORKSHEET)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--deploy-artifacts-dir", type=Path, default=DEFAULT_DEPLOY_ARTIFACTS_DIR)
    parser.add_argument("--candidate-scorer-summary", type=Path, default=DEFAULT_CANDIDATE_SCORER_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    summary = read_json(args.scanner_summary)
    outputs = summary.get("outputs", {})
    scanner_dir = args.scanner_summary.parent
    universe_path = resolve_output(outputs.get("order_universe_csv"), scanner_dir)
    top_orders_path = resolve_output(outputs.get("top_orders_csv"), scanner_dir)
    fold_audit_path = resolve_output(outputs.get("fold_audit_csv"), scanner_dir)
    candidates_path = resolve_output(outputs.get("candidates_csv"), scanner_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    data_stats = inspect_data(args.data)
    universe_stats = inspect_session_csv(universe_path, "order_universe")
    top_order_stats = inspect_session_csv(top_orders_path, "top_orders")
    worksheet_stats = inspect_session_csv(args.worksheet, "execution_worksheet")
    fold_stats = inspect_fold_audit(fold_audit_path)
    extended_stats = inspect_extended_features(args.extended_features)
    artifact_stats = inspect_model_artifacts(scanner_dir, args.deploy_artifacts_dir)
    script_stats = inspect_scripts()
    scorer_stats = inspect_candidate_scorer(args.candidate_scorer_summary)

    latest_data_session = data_stats.get("last_rth_session")
    universe_max_session = universe_stats.get("max_session")
    orders_max_session = top_order_stats.get("max_session")
    worksheet_max_session = worksheet_stats.get("max_session")
    extended_max_session = extended_stats.get("max_session")

    readiness = build_readiness(
        latest_data_session=str(latest_data_session or ""),
        universe_max_session=str(universe_max_session or ""),
        orders_max_session=str(orders_max_session or ""),
        worksheet_max_session=str(worksheet_max_session or ""),
        extended_max_session=str(extended_max_session or ""),
        artifact_stats=artifact_stats,
        script_stats=script_stats,
        scorer_stats=scorer_stats,
        top_order_stats=top_order_stats,
        worksheet_stats=worksheet_stats,
    )

    audit = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": "tqqq_q027_beta_resid_t075_s025_h45_deployment_readiness",
        "decision": readiness["decision"],
        "inputs": {
            "data": str(args.data),
            "scanner_summary": str(args.scanner_summary),
            "order_universe": str(universe_path),
            "top_orders": str(top_orders_path),
            "fold_audit": str(fold_audit_path),
            "candidates": str(candidates_path),
            "worksheet": str(args.worksheet),
            "extended_features": str(args.extended_features),
            "deploy_artifacts_dir": str(args.deploy_artifacts_dir),
            "candidate_scorer_summary": str(args.candidate_scorer_summary),
        },
        "scanner_summary": {
            "first_session": summary.get("first_session", ""),
            "last_session": summary.get("last_session", ""),
            "split_date": summary.get("split_date", ""),
            "tested_candidates": summary.get("tested_candidates", ""),
            "audit": summary.get("audit", {}),
            "top_rows": summary.get("top_rows", [])[:3],
        },
        "coverage": {
            "data": data_stats,
            "extended_features": extended_stats,
            "order_universe": universe_stats,
            "top_orders": top_order_stats,
            "execution_worksheet": worksheet_stats,
            "fold_audit": fold_stats,
        },
        "deploy_artifacts": artifact_stats,
        "candidate_scorer": scorer_stats,
        "script_capabilities": script_stats,
        "readiness": readiness,
    }

    json_path = args.out_dir / "q027_deployment_readiness_audit.json"
    md_path = args.out_dir / "q027_deployment_readiness_audit.md"
    json_path.write_text(json.dumps(to_native(audit), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "decision": readiness["decision"]}, indent=2))
    return 0


def resolve_output(value: Any, base_dir: Path) -> Path:
    if not value:
        return base_dir / "__missing__"
    path = Path(str(value))
    if path.is_absolute():
        return path
    return ROOT_DIR / path


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_data(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    timestamps = pd.read_csv(path, usecols=["timestamp"])
    parsed = pd.to_datetime(timestamps["timestamp"], utc=True, errors="coerce").dropna()
    sessions = load_rth_sessions(path)
    session_dates = sorted(str(value) for value in sessions)
    return {
        "exists": True,
        "rows": int(len(timestamps)),
        "first_timestamp_utc": str(parsed.min()) if len(parsed) else "",
        "last_timestamp_utc": str(parsed.max()) if len(parsed) else "",
        "rth_sessions": int(len(session_dates)),
        "first_rth_session": session_dates[0] if session_dates else "",
        "last_rth_session": session_dates[-1] if session_dates else "",
    }


def inspect_session_csv(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "label": label, "path": str(path)}
    header = pd.read_csv(path, nrows=0)
    stats: dict[str, Any] = {
        "exists": True,
        "label": label,
        "path": str(path),
        "columns": int(len(header.columns)),
    }
    usecols = [col for col in ["session_date", "signal_index", "label_outcome", "label_win"] if col in header.columns]
    frame = pd.read_csv(path, usecols=usecols) if usecols else pd.read_csv(path)
    stats["rows"] = int(len(frame))
    if "session_date" in frame.columns and len(frame):
        sessions = frame["session_date"].astype(str)
        stats.update(
            {
                "min_session": str(sessions.min()),
                "max_session": str(sessions.max()),
                "unique_sessions": int(sessions.nunique()),
                "max_rows_per_session": int(sessions.value_counts().max()),
            }
        )
    stats["has_future_label_columns"] = bool({"label_outcome", "label_win"} & set(header.columns))
    if "label_outcome" in frame.columns:
        stats["label_outcome_values"] = sorted(str(value) for value in frame["label_outcome"].dropna().unique())
    return stats


def inspect_fold_audit(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    frame = pd.read_csv(path)
    stats: dict[str, Any] = {"exists": True, "path": str(path), "rows": int(len(frame))}
    if len(frame):
        stats["last_fold"] = to_native(frame.tail(1).iloc[0].to_dict())
        if "selected_orders" in frame.columns:
            stats["total_selected_orders_reported"] = int(pd.to_numeric(frame["selected_orders"], errors="coerce").fillna(0).sum())
        if {"test_start", "test_end"}.issubset(frame.columns):
            stats["first_test_start"] = str(frame["test_start"].iloc[0])
            stats["last_test_end"] = str(frame["test_end"].iloc[-1])
    return stats


def inspect_extended_features(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    header = pd.read_csv(path, nrows=0)
    wanted = [
        "session_date",
        "tqqq_path_pre60_rows",
        "qqq_path_pre60_rows",
        "spy_path_pre60_rows",
        "uvxy_path_pre60_rows",
        "x_path_tqqq_pre60_beta_residual_pct",
    ]
    usecols = [col for col in wanted if col in header.columns]
    frame = pd.read_csv(path, usecols=usecols)
    stats: dict[str, Any] = {"exists": True, "path": str(path), "rows": int(len(frame)), "columns": int(len(header.columns))}
    if "session_date" in frame.columns and len(frame):
        sessions = frame["session_date"].astype(str)
        stats["min_session"] = str(sessions.min())
        stats["max_session"] = str(sessions.max())
        stats["unique_sessions"] = int(sessions.nunique())
    for col in usecols:
        if col == "session_date":
            continue
        series = pd.to_numeric(frame[col], errors="coerce")
        stats[f"{col}_non_null"] = int(series.notna().sum())
        if col.endswith("_rows"):
            stats[f"{col}_ge_60"] = int((series >= 60).sum())
    return stats


def inspect_model_artifacts(scanner_dir: Path, deploy_artifacts_dir: Path) -> dict[str, Any]:
    patterns = ("*.pkl", "*.pickle", "*.joblib", "*.model", "*.onnx")
    scanner_files: list[Path] = []
    deploy_files: list[Path] = []
    if scanner_dir.exists():
        for pattern in patterns:
            scanner_files.extend(scanner_dir.rglob(pattern))
    if deploy_artifacts_dir.exists():
        for pattern in patterns:
            deploy_files.extend(deploy_artifacts_dir.rglob(pattern))
    summary_path = deploy_artifacts_dir / "q027_action_policy_deploy_summary.json"
    schema_path = deploy_artifacts_dir / "q027_action_policy_feature_schema.json"
    deploy_summary = read_json_if_exists(summary_path)
    deploy_schema = read_json_if_exists(schema_path)
    return {
        "scanner_dir_exists": scanner_dir.exists(),
        "scanner_dir": str(scanner_dir),
        "deploy_artifacts_dir_exists": deploy_artifacts_dir.exists(),
        "deploy_artifacts_dir": str(deploy_artifacts_dir),
        "scanner_serialized_model_files": [str(path) for path in sorted(scanner_files)],
        "deploy_serialized_model_files": [str(path) for path in sorted(deploy_files)],
        "serialized_model_files": [str(path) for path in sorted([*scanner_files, *deploy_files])],
        "serialized_model_file_count": int(len(scanner_files) + len(deploy_files)),
        "deploy_summary_exists": summary_path.exists(),
        "deploy_schema_exists": schema_path.exists(),
        "deploy_summary": deploy_summary,
        "deploy_schema_feature_count": len(deploy_schema.get("feature_columns", [])) if deploy_schema else 0,
    }


def inspect_scripts() -> dict[str, Any]:
    scripts = [
        SCRIPTS_DIR / "scan_tqqq_limit_action_policy_ml.py",
        SCRIPTS_DIR / "train_tqqq_q027_deploy_artifacts.py",
        SCRIPTS_DIR / "score_tqqq_q027_deploy_candidates.py",
        SCRIPTS_DIR / "run_tqqq_q027_paper_watchlist_update.py",
        SCRIPTS_DIR / "build_tqqq_twostage_ml_execution_worksheet.py",
        SCRIPTS_DIR / "build_tqqq_fast_resolution_action_policy_inputs.py",
    ]
    capabilities: dict[str, Any] = {}
    deploy_pattern = re.compile(r"\b(deploy|live signal|next-session|next_session|predict_today)\b", re.IGNORECASE)
    serialize_pattern = re.compile(r"\b(joblib|pickle|dump\(|to_pickle|pkl)\b", re.IGNORECASE)
    for path in scripts:
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        capabilities[path.name] = {
            "exists": path.exists(),
            "mentions_deploy_or_next_session": bool(deploy_pattern.search(text)),
            "mentions_model_serialization": bool(serialize_pattern.search(text)),
        }
    return capabilities


def inspect_candidate_scorer(summary_path: Path) -> dict[str, Any]:
    summary = read_json_if_exists(summary_path)
    script_path = SCRIPTS_DIR / "score_tqqq_q027_deploy_candidates.py"
    return {
        "script_exists": script_path.exists(),
        "script": str(script_path),
        "summary_exists": summary_path.exists(),
        "summary": summary,
        "label_free_output_verified": summary.get("label_columns_in_output") == [],
        "decision": summary.get("decision", ""),
    }


def build_readiness(
    *,
    latest_data_session: str,
    universe_max_session: str,
    orders_max_session: str,
    worksheet_max_session: str,
    extended_max_session: str,
    artifact_stats: dict[str, Any],
    script_stats: dict[str, Any],
    scorer_stats: dict[str, Any],
    top_order_stats: dict[str, Any],
    worksheet_stats: dict[str, Any],
) -> dict[str, Any]:
    blockers: list[str] = []
    warnings: list[str] = []

    if latest_data_session and extended_max_session and extended_max_session < latest_data_session:
        blockers.append("extended_features_lag_latest_rth_session")
    if latest_data_session and universe_max_session and universe_max_session < latest_data_session:
        warnings.append("candidate_order_universe_does_not_cover_latest_rth_session")
    if latest_data_session and orders_max_session and orders_max_session < latest_data_session:
        warnings.append("selected_top_orders_do_not_cover_latest_rth_session")
    if latest_data_session and worksheet_max_session and worksheet_max_session < latest_data_session:
        warnings.append("execution_worksheet_do_not_cover_latest_rth_session")

    deploy_summary = artifact_stats.get("deploy_summary", {})
    deploy_model_created = bool(deploy_summary.get("decision") == "deploy_action_policy_artifact_created_source_signal_generator_still_required")
    if int(artifact_stats.get("serialized_model_file_count", 0)) == 0:
        blockers.append("no_serialized_fill_or_edge_model_artifact")

    scanner_serializes = any(item.get("mentions_model_serialization") for item in script_stats.values())
    if not scanner_serializes:
        blockers.append("current_scripts_do_not_serialize_q027_deploy_models")

    if top_order_stats.get("has_future_label_columns"):
        warnings.append("top_orders_are_historical_labeled_backtest_rows_not_a_live_signal_source")
    if worksheet_stats.get("has_future_label_columns"):
        warnings.append("worksheet_contains_historical_label_columns_for_audit_context")
    if deploy_model_created:
        warnings.append("q027_action_policy_deploy_artifact_exists")
    scorer_ready = bool(
        scorer_stats.get("script_exists")
        and scorer_stats.get("summary_exists")
        and scorer_stats.get("label_free_output_verified")
        and scorer_stats.get("decision") == "label_free_candidate_scorer_created_source_signal_generator_still_required"
    )
    blockers.append("source_signal_generator_for_unseen_sessions_missing")
    if not scorer_ready:
        blockers.append("label_free_candidate_scorer_for_unseen_sessions_missing")
    else:
        warnings.append("label_free_candidate_scorer_exists_smoke_uses_historical_rows")

    decision = "not_ready_for_automated_next_session_trading" if blockers else "ready_for_next_session_candidate_generation"
    required_next_steps = []
    if not deploy_model_created:
        required_next_steps.append("Train final q0.27 fill and edge models on prior completed sessions only and serialize model artifacts plus feature schema.")
    required_next_steps.append("Freeze a deploy-time source-signal generator that emits intraday candidates without label columns.")
    if not scorer_ready:
        required_next_steps.append("Create a label-free candidate scorer that applies the q0.27 artifact at signal time.")
    required_next_steps.extend(
        [
            "Rerun the label-free scorer on truly unseen-session candidates once the source generator exists.",
            "Keep the existing pre60 beta-residual gate, but compute its threshold from prior training sessions only.",
            "Emit a daily candidate order sheet that contains no label_outcome/label_win/future exit fields.",
        ]
    )

    return {
        "decision": decision,
        "can_refresh_historical_worksheet": True,
        "can_log_and_audit_paper_fills": True,
        "can_generate_unseen_next_session_orders": False,
        "has_q027_action_policy_deploy_artifact": deploy_model_created,
        "has_label_free_candidate_scorer": scorer_ready,
        "must_not_treat_current_worksheet_as_future_signal_generator": True,
        "blockers": blockers,
        "warnings": warnings,
        "required_next_steps": required_next_steps,
    }


def render_markdown(audit: dict[str, Any]) -> str:
    readiness = audit["readiness"]
    coverage = audit["coverage"]
    scanner = audit["scanner_summary"]
    fold_last = coverage.get("fold_audit", {}).get("last_fold", {})
    lines = [
        "# TQQQ q0.27 Deployment Readiness Audit",
        "",
        "## Decision",
        "",
        f"- decision: `{audit['decision']}`",
        f"- can refresh historical worksheet: `{readiness['can_refresh_historical_worksheet']}`",
        f"- can log/audit paper fills: `{readiness['can_log_and_audit_paper_fills']}`",
        f"- has q0.27 action-policy deploy artifact: `{readiness['has_q027_action_policy_deploy_artifact']}`",
        f"- has label-free candidate scorer: `{readiness['has_label_free_candidate_scorer']}`",
        f"- can generate unseen next-session orders: `{readiness['can_generate_unseen_next_session_orders']}`",
        "",
        "## Coverage",
        "",
        f"- RTH data: `{coverage['data'].get('first_rth_session', '')}` -> `{coverage['data'].get('last_rth_session', '')}` ({coverage['data'].get('rth_sessions', '')} sessions)",
        f"- extended features: `{coverage['extended_features'].get('min_session', '')}` -> `{coverage['extended_features'].get('max_session', '')}` ({coverage['extended_features'].get('unique_sessions', '')} sessions)",
        f"- action universe: `{coverage['order_universe'].get('min_session', '')}` -> `{coverage['order_universe'].get('max_session', '')}` ({coverage['order_universe'].get('rows', '')} rows)",
        f"- top orders: `{coverage['top_orders'].get('min_session', '')}` -> `{coverage['top_orders'].get('max_session', '')}` ({coverage['top_orders'].get('rows', '')} rows)",
        f"- worksheet: `{coverage['execution_worksheet'].get('min_session', '')}` -> `{coverage['execution_worksheet'].get('max_session', '')}` ({coverage['execution_worksheet'].get('rows', '')} rows)",
        "",
        "## Scanner Context",
        "",
        f"- scanner sessions: `{scanner.get('first_session', '')}` -> `{scanner.get('last_session', '')}`",
        f"- split date: `{scanner.get('split_date', '')}`",
        f"- context gate: `{scanner.get('audit', {}).get('context_veto_feature', '')} {scanner.get('audit', {}).get('context_veto_direction', '')} q{scanner.get('audit', {}).get('context_veto_quantile', '')}`",
        f"- latest fold: `{fold_last.get('test_start', '')}` -> `{fold_last.get('test_end', '')}`, selected orders `{fold_last.get('selected_orders', '')}`",
        "",
        "## Deploy Artifacts",
        "",
        f"- serialized model files: `{audit['deploy_artifacts'].get('serialized_model_file_count', '')}`",
        f"- deploy summary exists: `{audit['deploy_artifacts'].get('deploy_summary_exists', '')}`",
        f"- deploy schema feature count: `{audit['deploy_artifacts'].get('deploy_schema_feature_count', '')}`",
        f"- deploy decision: `{audit['deploy_artifacts'].get('deploy_summary', {}).get('decision', '')}`",
        "",
        "## Candidate Scorer",
        "",
        f"- script exists: `{audit['candidate_scorer'].get('script_exists', '')}`",
        f"- smoke summary exists: `{audit['candidate_scorer'].get('summary_exists', '')}`",
        f"- label-free output verified: `{audit['candidate_scorer'].get('label_free_output_verified', '')}`",
        f"- scorer decision: `{audit['candidate_scorer'].get('decision', '')}`",
        "",
        "## Blockers",
        "",
    ]
    if readiness["blockers"]:
        lines.extend(f"- `{item}`" for item in readiness["blockers"])
    else:
        lines.append("- none")
    lines.extend(["", "## Warnings", ""])
    if readiness["warnings"]:
        lines.extend(f"- `{item}`" for item in readiness["warnings"])
    else:
        lines.append("- none")
    lines.extend(["", "## Required Next Steps", ""])
    lines.extend(f"- {item}" for item in readiness["required_next_steps"])
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The current q0.27 package remains valid as a historical research package and paper-fill audit template. A q0.27 action-policy deploy artifact and label-free candidate scorer now exist, but automation is still blocked until an unlabeled source-signal generator exists for unseen sessions.",
            "",
        ]
    )
    return "\n".join(lines)


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
