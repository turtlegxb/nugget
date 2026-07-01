from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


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
    DEFAULT_CONTEXT_FEATURES,
    add_context_veto_feature,
    add_known_categorical_features,
    add_path_labels,
    build_universe,
    feature_matrix,
    load_order_universe,
    model_feature_columns,
    parse_brackets,
)


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1"
    / "fast_resolution_action_policy_orders.csv"
)
DEFAULT_SEEDS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1"
    / "fast_resolution_action_policy_seed_universe.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_q027_deploy_artifacts_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.signal_dedupe_policy = "action_best_per_signal"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}

    orders, feature_columns, merged_model_context_features = build_training_orders(args, sessions, date_ord)
    train_through = args.train_through_session or str(orders["session_date"].astype(str).max())
    train_orders = orders[orders["session_date"].astype(str) <= train_through].copy()
    if train_orders.empty:
        raise RuntimeError(f"No training orders remain through {train_through}")

    exit_spec = parse_brackets(args.brackets)[0]
    labeled = add_path_labels(train_orders, sessions, exit_spec, args)
    x_all = feature_matrix(labeled, feature_columns)
    model_bundle = fit_action_policy_models(x_all, labeled, args)
    scored = score_training_frame(labeled, x_all, model_bundle, args)
    thresholds = compute_deploy_thresholds(scored, model_bundle, args)

    selected = select_training_best_actions(scored, thresholds, args)
    artifact = build_artifact(
        args=args,
        model_bundle=model_bundle,
        feature_columns=feature_columns,
        thresholds=thresholds,
        train_through=train_through,
        merged_model_context_features=merged_model_context_features,
        training_rows=len(labeled),
        selected_rows=len(selected),
    )

    model_path = args.out_dir / "q027_action_policy_deploy_model.joblib"
    schema_path = args.out_dir / "q027_action_policy_feature_schema.json"
    summary_path = args.out_dir / "q027_action_policy_deploy_summary.json"
    report_path = args.out_dir / "q027_action_policy_deploy_report.md"
    scored_path = args.out_dir / "q027_action_policy_train_scored_actions.csv"
    selected_path = args.out_dir / "q027_action_policy_train_selected_actions.csv"

    joblib.dump(artifact, model_path)
    write_json(schema_path, build_schema(artifact))
    summary = build_summary(
        args=args,
        artifact=artifact,
        model_path=model_path,
        schema_path=schema_path,
        report_path=report_path,
        scored_path=scored_path,
        selected_path=selected_path,
        scored=scored,
        selected=selected,
    )
    write_json(summary_path, summary)
    report_path.write_text(render_report(summary), encoding="utf-8")
    scored.to_csv(scored_path, index=False)
    selected.to_csv(selected_path, index=False)

    print(json.dumps(to_native({"model": str(model_path), "summary": str(summary_path), "report": str(report_path), "decision": summary["decision"]}), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train deployable q0.27 TQQQ action-policy fill/edge models and thresholds."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--seed-universe", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--context-features", type=Path, default=DEFAULT_CONTEXT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-through-session", default="")
    parser.add_argument("--include-motifs", default="fast_resolution_limit")
    parser.add_argument("--include-sides", default="long")
    parser.add_argument("--include-windows", default="all")
    parser.add_argument("--universe-rank-mode", choices=("signal_count", "diverse"), default="diverse")
    parser.add_argument("--base-window-top-n", type=int, default=64)
    parser.add_argument("--chunksize", type=int, default=200000)
    parser.add_argument("--row-limit", type=int, default=0)
    parser.add_argument("--brackets", default="0.75:0.25:45")
    parser.add_argument("--quantile", type=float, default=0.27)
    parser.add_argument("--score-target", choices=("two_stage_win", "two_stage_ev", "binary_win", "stressed_ev"), default="two_stage_win")
    parser.add_argument("--action-tie-break", choices=("patient", "aggressive", "fill_probability"), default="patient")
    parser.add_argument("--allowed-offsets", default="3,4,5,6")
    parser.add_argument("--variant-contains", default="")
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--label-exit-adverse-per-share", type=float, default=0.05)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--max-trades-per-day", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-leaf-nodes", type=int, default=12)
    parser.add_argument("--min-samples-leaf", type=int, default=160)
    parser.add_argument("--min-edge-train-rows", type=int, default=300)
    parser.add_argument("--min-train-rows", type=int, default=1000)
    parser.add_argument("--min-train-signal-groups", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.045)
    parser.add_argument("--l2", type=float, default=0.10)
    parser.add_argument("--context-veto-feature", default="x_path_tqqq_pre60_beta_residual_pct")
    parser.add_argument("--context-veto-direction", choices=("keep_below", "keep_above"), default="keep_above")
    parser.add_argument("--context-veto-quantile", type=float, default=0.10)
    parser.add_argument("--context-veto-min-train-values", type=int, default=40)
    parser.add_argument("--model-context-features", default="")
    return parser


def build_training_orders(
    args: argparse.Namespace,
    sessions: dict[str, Any],
    date_ord: dict[str, int],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    universe = build_universe(args)
    orders = load_order_universe(args.orders, universe, args)
    orders = add_known_categorical_features(orders)
    orders = add_action_features(orders, sessions)
    orders = filter_allowed_offsets(orders, args)
    orders = filter_variant_contains(orders, args)
    orders = orders[orders["session_date"].astype(str).isin(date_ord)].copy()
    if orders.empty:
        raise RuntimeError("No orders remain after applying q0.27 deployment filters.")
    orders["date_ord"] = orders["session_date"].astype(str).map(date_ord).astype(int)
    orders, merged_model_context_features = add_model_context_features(orders, args)
    feature_columns = model_feature_columns(orders)
    orders = add_context_veto_feature(orders, args)
    return orders.reset_index(drop=True), feature_columns, merged_model_context_features


def fit_action_policy_models(
    x_all: pd.DataFrame,
    labeled: pd.DataFrame,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if len(labeled) < int(args.min_train_rows):
        raise RuntimeError(f"Need at least {args.min_train_rows} training rows; got {len(labeled)}")
    y_fill = labeled["label_filled"].astype(int).to_numpy()
    y_binary = labeled["label_win"].astype(int).to_numpy()
    y_ev = labeled["label_stressed_net_per_share"].astype(float).to_numpy()

    if args.score_target in {"two_stage_win", "two_stage_ev"}:
        filled_mask = labeled["label_filled"].astype(bool).to_numpy()
        if len(set(y_fill)) < 2:
            raise RuntimeError("Fill model needs both filled and unfilled examples.")
        if int(filled_mask.sum()) < int(args.min_edge_train_rows):
            raise RuntimeError(f"Need at least {args.min_edge_train_rows} filled rows; got {int(filled_mask.sum())}")
        fill_model = HistGradientBoostingClassifier(
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=args.l2,
            random_state=17,
        )
        fill_model.fit(x_all, y_fill)
        if args.score_target == "two_stage_win":
            if len(set(y_binary[filled_mask])) < 2:
                raise RuntimeError("Edge win model needs both positive and negative filled examples.")
            edge_model = HistGradientBoostingClassifier(
                max_iter=args.max_iter,
                learning_rate=args.learning_rate,
                max_leaf_nodes=args.max_leaf_nodes,
                min_samples_leaf=max(20, min(args.min_samples_leaf, int(filled_mask.sum()) // 5)),
                l2_regularization=args.l2,
                random_state=23,
            )
            edge_model.fit(x_all.loc[filled_mask], y_binary[filled_mask])
        else:
            edge_model = HistGradientBoostingRegressor(
                max_iter=args.max_iter,
                learning_rate=args.learning_rate,
                max_leaf_nodes=args.max_leaf_nodes,
                min_samples_leaf=max(20, min(args.min_samples_leaf, int(filled_mask.sum()) // 5)),
                l2_regularization=args.l2,
                random_state=23,
                loss="squared_error",
            )
            edge_model.fit(x_all.loc[filled_mask], y_ev[filled_mask])
        return {"fill_model": fill_model, "edge_model": edge_model, "direct_model": None}

    if args.score_target == "binary_win":
        if len(set(y_binary)) < 2:
            raise RuntimeError("Direct win model needs both positive and negative examples.")
        direct_model = HistGradientBoostingClassifier(
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=args.l2,
            random_state=31,
        )
        direct_model.fit(x_all, y_binary)
    else:
        direct_model = HistGradientBoostingRegressor(
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=args.l2,
            random_state=31,
            loss="squared_error",
        )
        direct_model.fit(x_all, y_ev)
    return {"fill_model": None, "edge_model": None, "direct_model": direct_model}


def score_training_frame(
    labeled: pd.DataFrame,
    x_all: pd.DataFrame,
    model_bundle: dict[str, Any],
    args: argparse.Namespace,
) -> pd.DataFrame:
    out = labeled.copy()
    if args.score_target in {"two_stage_win", "two_stage_ev"}:
        fill_prob = model_bundle["fill_model"].predict_proba(x_all)[:, 1]
        edge_model = model_bundle["edge_model"]
        if args.score_target == "two_stage_win":
            edge_score = edge_model.predict_proba(x_all)[:, 1]
        else:
            edge_score = edge_model.predict(x_all)
        action_score = fill_prob * edge_score
    elif args.score_target == "binary_win":
        action_score = model_bundle["direct_model"].predict_proba(x_all)[:, 1]
        fill_prob = np.full(len(out), np.nan)
        edge_score = action_score
    else:
        action_score = model_bundle["direct_model"].predict(x_all)
        fill_prob = np.full(len(out), np.nan)
        edge_score = action_score
    out["deploy_action_score"] = action_score
    out["deploy_fill_probability"] = fill_prob
    out["deploy_edge_score"] = edge_score
    return out


def compute_deploy_thresholds(
    scored: pd.DataFrame,
    model_bundle: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    if "_context_veto_value" in scored.columns:
        context_values = (
            scored[["session_date", "_context_veto_value"]]
            .drop_duplicates("session_date")["_context_veto_value"]
            .pipe(pd.to_numeric, errors="coerce")
            .dropna()
        )
    else:
        context_values = pd.Series(dtype=float)
    if len(context_values) < int(args.context_veto_min_train_values):
        raise RuntimeError(
            f"Need at least {args.context_veto_min_train_values} context sessions; got {len(context_values)}"
        )
    context_threshold = float(np.quantile(context_values.to_numpy(dtype=float), float(args.context_veto_quantile)))
    if args.context_veto_direction == "keep_below":
        context_keep = pd.to_numeric(scored["_context_veto_value"], errors="coerce") < context_threshold
    else:
        context_keep = pd.to_numeric(scored["_context_veto_value"], errors="coerce") > context_threshold

    indices = np.where(context_keep.fillna(False).to_numpy(dtype=bool))[0]
    train_best = best_action_per_signal(
        labeled=scored,
        indices=indices,
        scores=scored.iloc[indices]["deploy_action_score"].to_numpy(dtype=float),
        fill_probabilities=scored.iloc[indices]["deploy_fill_probability"].fillna(0.0).to_numpy(dtype=float),
        args=args,
    )
    if len(train_best) < int(args.min_train_signal_groups):
        raise RuntimeError(f"Need at least {args.min_train_signal_groups} train signal groups; got {len(train_best)}")
    action_threshold = float(np.quantile(train_best["_action_score"].to_numpy(dtype=float), float(args.quantile)))
    return {
        "action_score_quantile": float(args.quantile),
        "action_score_threshold": action_threshold,
        "context_veto_feature": str(args.context_veto_feature),
        "context_veto_direction": str(args.context_veto_direction),
        "context_veto_quantile": float(args.context_veto_quantile),
        "context_veto_threshold": context_threshold,
        "context_train_sessions": int(len(context_values)),
        "threshold_train_signal_groups": int(len(train_best)),
    }


def select_training_best_actions(
    scored: pd.DataFrame,
    thresholds: dict[str, Any],
    args: argparse.Namespace,
) -> pd.DataFrame:
    context_values = pd.to_numeric(scored["_context_veto_value"], errors="coerce")
    if args.context_veto_direction == "keep_below":
        context_keep = context_values < float(thresholds["context_veto_threshold"])
    else:
        context_keep = context_values > float(thresholds["context_veto_threshold"])
    indices = np.where(context_keep.fillna(False).to_numpy(dtype=bool))[0]
    best = best_action_per_signal(
        labeled=scored,
        indices=indices,
        scores=scored.iloc[indices]["deploy_action_score"].to_numpy(dtype=float),
        fill_probabilities=scored.iloc[indices]["deploy_fill_probability"].fillna(0.0).to_numpy(dtype=float),
        args=args,
    )
    picked = best[best["_action_score"] >= float(thresholds["action_score_threshold"])]["_picked_index"].to_numpy(dtype=int)
    selected = scored.iloc[picked].copy()
    selected["deploy_context_keep"] = True
    selected["deploy_action_threshold"] = float(thresholds["action_score_threshold"])
    selected["deploy_context_veto_threshold"] = float(thresholds["context_veto_threshold"])
    return selected.sort_values(["session_date", "signal_index"]).reset_index(drop=True)


def build_artifact(
    *,
    args: argparse.Namespace,
    model_bundle: dict[str, Any],
    feature_columns: list[str],
    thresholds: dict[str, Any],
    train_through: str,
    merged_model_context_features: list[str],
    training_rows: int,
    selected_rows: int,
) -> dict[str, Any]:
    return {
        "artifact_type": "tqqq_q027_action_policy_deploy_model",
        "artifact_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "instrument": "TQQQ",
        "valid_for_sessions_after": train_through,
        "models": model_bundle,
        "feature_columns": feature_columns,
        "thresholds": thresholds,
        "config": {
            "data": str(args.data),
            "orders": str(args.orders),
            "seed_universe": str(args.seed_universe),
            "context_features": str(args.context_features),
            "train_through_session": train_through,
            "include_motifs": str(args.include_motifs),
            "include_sides": str(args.include_sides),
            "include_windows": str(args.include_windows),
            "allowed_offsets": str(args.allowed_offsets),
            "variant_contains": str(args.variant_contains or ""),
            "brackets": str(args.brackets),
            "score_target": str(args.score_target),
            "action_tie_break": str(args.action_tie_break),
            "fill_through_cents": float(args.fill_through_cents),
            "label_exit_adverse_per_share": float(args.label_exit_adverse_per_share),
            "commission_per_share_side": float(args.commission_per_share_side),
            "model_context_features": merged_model_context_features,
            "max_iter": int(args.max_iter),
            "max_leaf_nodes": int(args.max_leaf_nodes),
            "min_samples_leaf": int(args.min_samples_leaf),
            "learning_rate": float(args.learning_rate),
            "l2": float(args.l2),
        },
        "training": {
            "rows": int(training_rows),
            "selected_rows_under_deploy_threshold": int(selected_rows),
            "future_label_columns_used_for_training_only": True,
            "candidate_scoring_requires_no_label_columns": True,
        },
    }


def build_schema(artifact: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact_type": artifact["artifact_type"],
        "artifact_version": artifact["artifact_version"],
        "valid_for_sessions_after": artifact["valid_for_sessions_after"],
        "feature_columns": artifact["feature_columns"],
        "thresholds": artifact["thresholds"],
        "config": artifact["config"],
    }


def build_summary(
    *,
    args: argparse.Namespace,
    artifact: dict[str, Any],
    model_path: Path,
    schema_path: Path,
    report_path: Path,
    scored_path: Path,
    selected_path: Path,
    scored: pd.DataFrame,
    selected: pd.DataFrame,
) -> dict[str, Any]:
    label_stats = {
        "training_rows": int(len(scored)),
        "training_sessions": int(scored["session_date"].astype(str).nunique()),
        "training_first_session": str(scored["session_date"].astype(str).min()),
        "training_last_session": str(scored["session_date"].astype(str).max()),
        "filled_rows": int(scored["label_filled"].astype(bool).sum()),
        "fill_rate": float(scored["label_filled"].astype(bool).mean()),
        "label_win_rate_all_rows": float(scored["label_win"].astype(bool).mean()),
        "label_win_rate_filled_rows": float(scored.loc[scored["label_filled"].astype(bool), "label_win"].astype(bool).mean()),
        "selected_rows_under_deploy_threshold": int(len(selected)),
        "selected_sessions_under_deploy_threshold": int(selected["session_date"].astype(str).nunique()) if len(selected) else 0,
    }
    return {
        "decision": "deploy_action_policy_artifact_created_source_signal_generator_still_required",
        "model": str(model_path),
        "schema": str(schema_path),
        "report": str(report_path),
        "train_scored_actions": str(scored_path),
        "train_selected_actions": str(selected_path),
        "artifact_type": artifact["artifact_type"],
        "valid_for_sessions_after": artifact["valid_for_sessions_after"],
        "feature_count": int(len(artifact["feature_columns"])),
        "thresholds": artifact["thresholds"],
        "label_stats": label_stats,
        "config": artifact["config"],
        "remaining_deployment_gap": [
            "A source-signal generator still must emit unlabeled intraday candidate signals for unseen sessions.",
            "A candidate scorer must apply this artifact at signal time and write a label-free daily order sheet.",
            "Live queue/fill telemetry is still required before promotion.",
        ],
    }


def render_report(summary: dict[str, Any]) -> str:
    stats = summary["label_stats"]
    thresholds = summary["thresholds"]
    lines = [
        "# TQQQ q0.27 Action-Policy Deploy Artifact",
        "",
        "## Decision",
        "",
        f"- decision: `{summary['decision']}`",
        f"- valid for sessions after: `{summary['valid_for_sessions_after']}`",
        f"- feature count: `{summary['feature_count']}`",
        "",
        "## Training Coverage",
        "",
        f"- sessions: `{stats['training_first_session']}` -> `{stats['training_last_session']}` ({stats['training_sessions']})",
        f"- rows: `{stats['training_rows']}`",
        f"- filled rows: `{stats['filled_rows']}` ({stats['fill_rate']:.1%})",
        f"- label win rate, all rows: `{stats['label_win_rate_all_rows']:.1%}`",
        f"- label win rate, filled rows: `{stats['label_win_rate_filled_rows']:.1%}`",
        f"- selected rows under deploy threshold on training data: `{stats['selected_rows_under_deploy_threshold']}`",
        "",
        "## Thresholds",
        "",
        f"- action score threshold: `{thresholds['action_score_threshold']}` at q`{thresholds['action_score_quantile']}`",
        f"- context veto: `{thresholds['context_veto_feature']} {thresholds['context_veto_direction']} train q{thresholds['context_veto_quantile']}`",
        f"- context threshold: `{thresholds['context_veto_threshold']}` from `{thresholds['context_train_sessions']}` sessions",
        f"- threshold train signal groups: `{thresholds['threshold_train_signal_groups']}`",
        "",
        "## Files",
        "",
        f"- model: `{summary['model']}`",
        f"- schema: `{summary['schema']}`",
        f"- train scored actions: `{summary['train_scored_actions']}`",
        f"- train selected actions: `{summary['train_selected_actions']}`",
        "",
        "## Remaining Deployment Gap",
        "",
    ]
    lines.extend(f"- {item}" for item in summary["remaining_deployment_gap"])
    lines.append("")
    return "\n".join(lines)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(to_native(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
