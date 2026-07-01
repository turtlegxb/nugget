from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_scalps import to_native  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_limit_action_policy_ml import (  # noqa: E402
    add_action_features,
    add_model_context_features,
    best_action_per_signal,
    filter_allowed_offsets,
    filter_variant_contains,
)
from scan_tqqq_limit_order_manufacturing_ml import (  # noqa: E402
    add_context_veto_feature,
    add_known_categorical_features,
    feature_matrix,
)


DEFAULT_MODEL = (
    ROOT_DIR
    / "data/research/tqqq_q027_deploy_artifacts_20260629_v1"
    / "q027_action_policy_deploy_model.joblib"
)
DEFAULT_CANDIDATES = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1"
    / "fast_resolution_action_policy_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_q027_deploy_candidate_score_smoke_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score label-free TQQQ q0.27 action-policy candidate orders with a deploy artifact."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--candidate-orders", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--session-date", default="")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args(argv)

    artifact = joblib.load(args.model)
    config = dict(artifact["config"])
    score_args = argparse.Namespace(
        data=Path(config["data"]),
        context_features=Path(config["context_features"]),
        allowed_offsets=str(config["allowed_offsets"]),
        variant_contains=str(config.get("variant_contains", "")),
        model_context_features=",".join(config.get("model_context_features", [])),
        context_veto_feature=str(artifact["thresholds"]["context_veto_feature"]),
        context_veto_direction=str(artifact["thresholds"]["context_veto_direction"]),
        context_veto_quantile=float(artifact["thresholds"]["context_veto_quantile"]),
        action_tie_break=str(config["action_tie_break"]),
    )
    score_args.signal_dedupe_policy = "action_best_per_signal"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_rth_sessions(score_args.data)
    candidates = pd.read_csv(args.candidate_orders)
    candidates["session_date"] = candidates["session_date"].astype(str)
    if args.session_date:
        candidates = candidates[candidates["session_date"].eq(str(args.session_date))].copy()
    candidates = candidates[candidates["session_date"].isin(sessions)].copy()
    if candidates.empty and not args.allow_empty:
        raise RuntimeError("No candidate rows remain after session filters.")

    scored = score_candidates(candidates, sessions, artifact, score_args)
    selected = select_candidates(scored, artifact, score_args)
    scored_live = drop_training_only_columns(scored)
    selected_live = drop_training_only_columns(selected)
    add_exit_columns(selected_live, artifact)

    scored_path = args.out_dir / "q027_deploy_scored_candidates_label_free.csv"
    selected_path = args.out_dir / "q027_deploy_selected_orders_label_free.csv"
    summary_path = args.out_dir / "q027_deploy_candidate_score_summary.json"
    report_path = args.out_dir / "q027_deploy_candidate_score_report.md"
    scored_live.to_csv(scored_path, index=False)
    selected_live.to_csv(selected_path, index=False)
    summary = build_summary(
        args=args,
        artifact=artifact,
        candidates=candidates,
        scored=scored_live,
        selected=selected_live,
        scored_path=scored_path,
        selected_path=selected_path,
        report_path=report_path,
    )
    write_json(summary_path, summary)
    report_path.write_text(render_report(summary), encoding="utf-8")
    print(json.dumps(to_native({"summary": str(summary_path), "report": str(report_path), "selected_orders": len(selected_live), "decision": summary["decision"]}), indent=2, sort_keys=True))
    return 0


def score_candidates(
    candidates: pd.DataFrame,
    sessions: dict[str, Any],
    artifact: dict[str, Any],
    score_args: argparse.Namespace,
) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()
    frame = add_known_categorical_features(candidates)
    frame = add_action_features(frame, sessions)
    frame = filter_allowed_offsets(frame, score_args)
    frame = filter_variant_contains(frame, score_args)
    frame, _ = add_model_context_features(frame, score_args)
    frame = add_context_veto_feature(frame, score_args)
    feature_columns = list(artifact["feature_columns"])
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise RuntimeError(f"Candidate rows are missing required deploy features: {missing}")
    x_all = feature_matrix(frame, feature_columns)

    models = artifact["models"]
    if models["fill_model"] is not None:
        fill_prob = models["fill_model"].predict_proba(x_all)[:, 1]
        if artifact["config"]["score_target"] == "two_stage_win":
            edge_score = models["edge_model"].predict_proba(x_all)[:, 1]
        else:
            edge_score = models["edge_model"].predict(x_all)
        action_score = fill_prob * edge_score
    elif artifact["config"]["score_target"] == "binary_win":
        action_score = models["direct_model"].predict_proba(x_all)[:, 1]
        fill_prob = np.full(len(frame), np.nan)
        edge_score = action_score
    else:
        action_score = models["direct_model"].predict(x_all)
        fill_prob = np.full(len(frame), np.nan)
        edge_score = action_score

    out = frame.copy()
    out["deploy_action_score"] = action_score
    out["deploy_fill_probability"] = fill_prob
    out["deploy_edge_score"] = edge_score
    context_values = pd.to_numeric(out["_context_veto_value"], errors="coerce")
    threshold = float(artifact["thresholds"]["context_veto_threshold"])
    if artifact["thresholds"]["context_veto_direction"] == "keep_below":
        out["deploy_context_keep"] = context_values < threshold
    else:
        out["deploy_context_keep"] = context_values > threshold
    out["deploy_action_threshold"] = float(artifact["thresholds"]["action_score_threshold"])
    out["deploy_context_veto_threshold"] = threshold
    out["deploy_model_valid_for_sessions_after"] = str(artifact["valid_for_sessions_after"])
    return out


def select_candidates(
    scored: pd.DataFrame,
    artifact: dict[str, Any],
    score_args: argparse.Namespace,
) -> pd.DataFrame:
    if scored.empty:
        return scored.copy()
    indices = np.where(scored["deploy_context_keep"].fillna(False).to_numpy(dtype=bool))[0]
    if len(indices) == 0:
        return scored.iloc[[]].copy()
    best = best_action_per_signal(
        labeled=scored,
        indices=indices,
        scores=scored.iloc[indices]["deploy_action_score"].to_numpy(dtype=float),
        fill_probabilities=scored.iloc[indices]["deploy_fill_probability"].fillna(0.0).to_numpy(dtype=float),
        args=score_args,
    )
    picked = best[best["_action_score"] >= float(artifact["thresholds"]["action_score_threshold"])]["_picked_index"].to_numpy(dtype=int)
    return scored.iloc[picked].sort_values(["session_date", "signal_index"]).reset_index(drop=True)


def drop_training_only_columns(frame: pd.DataFrame) -> pd.DataFrame:
    drop_prefixes = ("label_",)
    drop_exact = {
        "_context_veto_value",
        "_picked_index",
        "_action_score",
        "_action_fill_probability",
        "date_ord",
    }
    columns = [
        column
        for column in frame.columns
        if not column.startswith(drop_prefixes) and column not in drop_exact
    ]
    return frame[columns].copy()


def add_exit_columns(frame: pd.DataFrame, artifact: dict[str, Any]) -> None:
    if frame.empty:
        return
    target, stop, hold = str(artifact["config"]["brackets"]).split(":")
    frame["wf_target_per_share"] = float(target)
    frame["wf_stop_per_share"] = float(stop)
    frame["wf_max_hold_minutes"] = int(float(hold))
    frame["wf_failure_exit_minutes"] = 0
    frame["wf_failure_min_favorable"] = 0.0
    frame["wf_lock_trigger"] = 0.0
    frame["wf_lock_profit"] = 0.0
    frame["wf_trail_start"] = 0.0
    frame["wf_trail_distance"] = 0.0
    frame["position_scale"] = 1.0
    frame["ml_selection_source"] = "q027_deploy_artifact_label_free_scorer"
    frame["ml_fill_through_cents"] = float(artifact["config"]["fill_through_cents"])


def build_summary(
    *,
    args: argparse.Namespace,
    artifact: dict[str, Any],
    candidates: pd.DataFrame,
    scored: pd.DataFrame,
    selected: pd.DataFrame,
    scored_path: Path,
    selected_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    selected_sessions = int(selected["session_date"].astype(str).nunique()) if len(selected) else 0
    latest_session = str(candidates["session_date"].astype(str).max()) if len(candidates) else ""
    valid_after = str(artifact["valid_for_sessions_after"])
    return {
        "decision": "label_free_candidate_scorer_created_source_signal_generator_still_required",
        "model": str(args.model),
        "candidate_orders": str(args.candidate_orders),
        "session_date_filter": str(args.session_date or ""),
        "candidate_rows": int(len(candidates)),
        "scored_rows": int(len(scored)),
        "selected_orders": int(len(selected)),
        "selected_sessions": selected_sessions,
        "latest_candidate_session": latest_session,
        "model_valid_for_sessions_after": valid_after,
        "is_smoke_on_training_or_historical_session": bool(latest_session and latest_session <= valid_after),
        "label_columns_in_output": [column for column in selected.columns if column.startswith("label_")],
        "outputs": {
            "scored_candidates": str(scored_path),
            "selected_orders": str(selected_path),
            "report": str(report_path),
        },
        "remaining_deployment_gap": [
            "A source-signal generator still must emit unseen-session candidate action rows.",
            "The scorer should be rerun on truly new candidate rows after the source generator exists.",
            "Live queue/fill telemetry is still required before promotion.",
        ],
    }


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# TQQQ q0.27 Deploy Candidate Scorer",
        "",
        "## Decision",
        "",
        f"- decision: `{summary['decision']}`",
        f"- candidate rows: `{summary['candidate_rows']}`",
        f"- scored rows: `{summary['scored_rows']}`",
        f"- selected orders: `{summary['selected_orders']}`",
        f"- selected sessions: `{summary['selected_sessions']}`",
        f"- latest candidate session: `{summary['latest_candidate_session']}`",
        f"- model valid for sessions after: `{summary['model_valid_for_sessions_after']}`",
        f"- smoke on training/historical session: `{summary['is_smoke_on_training_or_historical_session']}`",
        f"- label columns in selected output: `{summary['label_columns_in_output']}`",
        "",
        "## Outputs",
        "",
    ]
    for key, value in summary["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Remaining Deployment Gap", ""])
    lines.extend(f"- {item}" for item in summary["remaining_deployment_gap"])
    lines.append("")
    return "\n".join(lines)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(to_native(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
