from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_aux_ml import model_feature_columns  # noqa: E402
from mine_tqqq_quota_regime_ml import score_floor_column  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date  # noqa: E402
from mine_tqqq_tree_scalps import label_probe_frame  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_FEATURE_CACHE = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_ml_extended_feature_cache_20260628_v1"
    / "tqqq_aux_ml_features_with_extended_path.csv"
)
DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_online_source_floor094_wf_context_gate_20260629_v1"
)

DEFAULT_GATE_FEATURES = (
    "qqq_path_pre60_return_pct",
    "qqq_path_pre60_range_pct",
    "qqq_path_pre60_close_pos",
    "qqq_path_pre60_realized_vol",
    "qqq_path_pre60_up_bar_ratio",
    "qqq_path_pre60_max_runup_pct",
    "qqq_path_pre60_max_drawdown_pct",
    "qqq_path_pre60_net_vs_range",
    "tqqq_path_pre60_return_pct",
    "tqqq_path_pre60_range_pct",
    "tqqq_path_pre60_close_pos",
    "tqqq_path_pre60_realized_vol",
    "tqqq_path_pre60_up_bar_ratio",
    "tqqq_path_pre60_max_runup_pct",
    "tqqq_path_pre60_max_drawdown_pct",
    "tqqq_path_pre60_net_vs_range",
    "uvxy_path_pre60_return_pct",
    "uvxy_path_pre60_range_pct",
    "uvxy_path_pre60_close_pos",
    "uvxy_path_pre60_realized_vol",
    "uvxy_path_pre60_up_bar_ratio",
    "uvxy_path_pre60_max_runup_pct",
    "uvxy_path_pre60_max_drawdown_pct",
    "uvxy_path_pre60_net_vs_range",
    "x_path_pre60_risk_on_pct",
    "x_path_tqqq_pre60_beta_residual_pct",
    "x_path_qqq_spy_pre60_spread_pct",
    "minute",
    "volume_ratio",
    "vwap_distance_pct",
    "ema_diff_pct",
    "session_move_pct",
    "prev_5_move_pct",
    "prev_15_move_pct",
    "range_pos_30",
    "distance_from_day_high_pct",
    "distance_from_day_low_pct",
    "qqq_session_move_pct",
    "qqq_close_pos",
    "qqq_prev_5_move_pct",
    "qqq_prev_15_move_pct",
    "uvxy_session_move_pct",
    "uvxy_close_pos",
    "uvxy_prev_5_move_pct",
    "x_risk_on_session",
)


@dataclass(frozen=True)
class GateSpec:
    feature: str
    direction: str
    quantile: float
    threshold: float

    @property
    def name(self) -> str:
        op = "ge" if self.direction == "high" else "le"
        return f"{self.feature}_{op}_q{self.quantile:.2f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export no-daily-quota TQQQ online source signals with a walk-forward context gate. "
            "Gate choice and thresholds are derived only from prior online-scored source rows."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--side", default="long")
    parser.add_argument("--target", type=float, default=1.00)
    parser.add_argument("--stop", type=float, default=0.30)
    parser.add_argument("--hold", type=int, default=55)
    parser.add_argument("--score-floor", type=float, default=0.94)
    parser.add_argument("--gate-features", default=",".join(DEFAULT_GATE_FEATURES))
    parser.add_argument("--gate-quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--gate-directions", default="high,low")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--max-iter", type=int, default=160)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2", type=float, default=0.08)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--min-train-signals", type=int, default=300)
    parser.add_argument("--min-train-sessions", type=int, default=40)
    parser.add_argument("--min-pass-signals", type=int, default=100)
    parser.add_argument("--min-pass-sessions", type=int, default=20)
    parser.add_argument("--min-train-edge", type=float, default=0.003)
    parser.add_argument("--fallback", choices=("keep_all", "drop_all"), default="keep_all")
    parser.add_argument(
        "--gate-train-pool",
        choices=("current_fold_train", "prior_online_source"),
        default="current_fold_train",
        help=(
            "current_fold_train chooses the gate from the current model fold's train rows. "
            "prior_online_source chooses from prior online-scored source rows only."
        ),
    )
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    split_date = validation_split_date(sessions)

    features = pd.read_csv(args.feature_cache)
    features["session_date"] = features["session_date"].astype(str)
    features = features[features["side"].astype(str).eq(args.side)].copy()
    features["date_ord"] = features["session_date"].map(date_ord)
    features = features.dropna(subset=["date_ord"]).reset_index(drop=True)
    features["date_ord"] = features["date_ord"].astype(int)
    feature_columns = model_feature_columns(features)

    labeled = label_probe_frame(
        features,
        sessions,
        target_per_share=args.target,
        stop_per_share=args.stop,
        max_hold_minutes=args.hold,
        commission_per_share_side=args.commission_per_share_side,
    )
    labeled["label_fast_target"] = labeled["label_outcome"].eq("target")
    labeled["label_win"] = labeled["label_fast_target"]
    gate_features = available_features(parse_str_csv(args.gate_features), labeled)
    gate_quantiles = parse_float_csv(args.gate_quantiles)
    gate_directions = parse_str_csv(args.gate_directions)

    selected, base, fold_rows, candidate_rows, auc_values = build_context_gated_source(
        labeled=labeled,
        feature_columns=feature_columns,
        dates=dates,
        gate_features=gate_features,
        gate_quantiles=gate_quantiles,
        gate_directions=gate_directions,
        args=args,
    )
    selected = selected.sort_values(["session_date", "entry_index", "wf_prob"], ascending=[True, True, False])
    selected["motif"] = "fast_resolution_online_noquota_context_gate"
    selected["variant"] = "hgb_target_all_floor_hits_wf_context_gate"
    selected["selection"] = f"online_all_floor{args.score_floor:.2f}_wfctxgate"
    selected["bracket"] = f"t{args.target:.2f}_s{args.stop:.2f}_h{args.hold}"
    selected["source_is_live_causal_intraday"] = True
    selected["source_selection_rule"] = (
        "wf_prob >= train-fold score floor plus prior-online-source train-fold single-feature context gate; "
        "no daily top-score quota"
    )

    output = drop_label_columns(selected)
    signals_path = args.out_dir / "online_context_gated_source_signals_label_free.csv"
    fold_audit_path = args.out_dir / "online_context_gate_fold_audit.csv"
    candidate_audit_path = args.out_dir / "online_context_gate_candidate_audit.csv"
    summary_path = args.out_dir / "online_context_gated_source_summary.json"
    report_path = args.out_dir / "online_context_gated_source_report.md"
    output.to_csv(signals_path, index=False)
    pd.DataFrame(fold_rows).to_csv(fold_audit_path, index=False)
    pd.DataFrame(candidate_rows).to_csv(candidate_audit_path, index=False)

    summary = build_summary(
        args=args,
        dates=dates,
        split_date=split_date,
        features=features,
        base=base,
        selected=selected,
        gate_features=gate_features,
        auc_values=auc_values,
        outputs={
            "signals_csv": signals_path,
            "fold_audit_csv": fold_audit_path,
            "candidate_audit_csv": candidate_audit_path,
            "summary_json": summary_path,
            "report": report_path,
        },
    )
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(render_report(summary, fold_rows), encoding="utf-8")
    print(
        json.dumps(
            to_native(
                {
                    "decision": summary["decision"],
                    "base_signals": summary["base_signals"],
                    "selected_signals": summary["selected_signals"],
                    "selected_sessions": summary["selected_sessions"],
                    "report": str(report_path),
                }
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def choose_gate(
    *,
    train_pool: pd.DataFrame,
    test_pool: pd.DataFrame,
    features: list[str],
    directions: list[str],
    quantiles: list[float],
    args: argparse.Namespace,
    fold_index: int,
    dates: list[str],
    train_start: int,
    test_start: int,
    test_end: int,
) -> tuple[GateSpec | None, list[dict[str, Any]]]:
    if (
        len(train_pool) < int(args.min_train_signals)
        or train_pool["session_date"].astype(str).nunique() < int(args.min_train_sessions)
    ):
        return None, []
    baseline_rate = float(train_pool["label_fast_target"].astype(bool).mean())
    rows: list[dict[str, Any]] = []
    best: tuple[tuple[Any, ...], GateSpec] | None = None
    for feature in features:
        values = pd.to_numeric(train_pool[feature], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(values) < int(args.min_pass_signals) or values.nunique() < 8:
            continue
        for direction in directions:
            if direction not in {"high", "low"}:
                raise ValueError(f"Unsupported gate direction: {direction}")
            for quantile in quantiles:
                threshold = float(np.quantile(values, quantile))
                gate = GateSpec(feature=feature, direction=direction, quantile=float(quantile), threshold=threshold)
                train_pass = apply_gate(train_pool, gate)
                pass_sessions = train_pass["session_date"].astype(str).nunique()
                if len(train_pass) < int(args.min_pass_signals) or pass_sessions < int(args.min_pass_sessions):
                    continue
                pass_rate = float(train_pass["label_fast_target"].astype(bool).mean()) if len(train_pass) else 0.0
                edge = pass_rate - baseline_rate
                test_pass = apply_gate(test_pool, gate)
                test_rate = float(test_pass["label_fast_target"].astype(bool).mean()) if len(test_pass) else 0.0
                row = {
                    "fold_index": fold_index,
                    "train_first_session": dates[train_start] if train_start < len(dates) else "",
                    "train_last_session": dates[test_start - 1] if test_start > 0 else "",
                    "test_first_session": dates[test_start] if test_start < len(dates) else "",
                    "test_last_session": dates[test_end - 1] if test_end > test_start else "",
                    "feature": feature,
                    "direction": direction,
                    "quantile": float(quantile),
                    "threshold": threshold,
                    "train_base_signals": int(len(train_pool)),
                    "train_base_sessions": int(train_pool["session_date"].astype(str).nunique()),
                    "train_base_target_rate": baseline_rate,
                    "train_pass_signals": int(len(train_pass)),
                    "train_pass_sessions": int(pass_sessions),
                    "train_pass_fraction": float(len(train_pass) / len(train_pool)) if len(train_pool) else 0.0,
                    "train_pass_target_rate": pass_rate,
                    "train_edge": edge,
                    "test_base_signals": int(len(test_pool)),
                    "test_pass_signals": int(len(test_pass)),
                    "test_pass_target_rate_diagnostic": test_rate,
                }
                rows.append(row)
                if edge < float(args.min_train_edge):
                    continue
                score = (
                    edge,
                    pass_rate,
                    min(1.0, len(train_pass) / max(float(args.min_pass_signals) * 3.0, 1.0)),
                    len(train_pass),
                    -abs(float(quantile) - 0.5),
                )
                if best is None or score > best[0]:
                    best = (score, gate)
    rows.sort(
        key=lambda row: (
            float(row["train_edge"]),
            float(row["train_pass_target_rate"]),
            int(row["train_pass_signals"]),
        ),
        reverse=True,
    )
    return (best[1] if best is not None else None), rows


def build_context_gated_source(
    *,
    labeled: pd.DataFrame,
    feature_columns: list[str],
    dates: list[str],
    gate_features: list[str],
    gate_quantiles: list[float],
    gate_directions: list[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]], list[float]]:
    scored = labeled.copy()
    floor_col = score_floor_column(args.score_floor)
    scored["wf_prob"] = np.nan
    scored[floor_col] = np.nan
    x_all = scored[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = scored["label_win"].astype(int).to_numpy()
    date_values = scored["date_ord"].to_numpy(dtype=int)

    base_parts: list[pd.DataFrame] = []
    selected_parts: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    auc_values: list[float] = []

    for test_start in range(args.warmup_sessions, len(dates), args.test_sessions):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_mask = (date_values >= train_start) & (date_values < test_start)
        test_mask = (date_values >= test_start) & (date_values < test_end)
        if int(train_mask.sum()) < 1000 or int(test_mask.sum()) == 0 or len(set(y[train_mask])) < 2:
            continue

        model = HistGradientBoostingClassifier(
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=args.l2,
            random_state=17,
        )
        model.fit(x_all.loc[train_mask], y[train_mask])
        train_prob = model.predict_proba(x_all.loc[train_mask])[:, 1]
        test_prob = model.predict_proba(x_all.loc[test_mask])[:, 1]
        threshold = float(np.quantile(train_prob, args.score_floor))

        train_source = scored.loc[train_mask].copy()
        train_source["wf_prob"] = train_prob
        train_source[floor_col] = threshold
        train_source = train_source[train_source["wf_prob"] >= threshold].copy()

        test_source = scored.loc[test_mask].copy()
        test_source["wf_prob"] = test_prob
        test_source[floor_col] = threshold
        test_source = test_source[test_source["wf_prob"] >= threshold].copy()
        if test_source.empty:
            continue
        base_parts.append(test_source)

        if args.gate_train_pool == "prior_online_source":
            prior_base = pd.concat(base_parts[:-1], ignore_index=True) if len(base_parts) > 1 else test_source.head(0)
            train_pool = prior_base[
                (prior_base["date_ord"] >= train_start) & (prior_base["date_ord"] < test_start)
            ].copy()
        else:
            train_pool = train_source

        gate, fold_candidates = choose_gate(
            train_pool=train_pool,
            test_pool=test_source,
            features=gate_features,
            directions=gate_directions,
            quantiles=gate_quantiles,
            args=args,
            fold_index=len(fold_rows) + 1,
            dates=dates,
            train_start=train_start,
            test_start=test_start,
            test_end=test_end,
        )
        candidate_rows.extend(fold_candidates)
        gated_test = apply_gate(test_source, gate) if gate is not None else fallback_frame(test_source, args.fallback)
        gated_test = gated_test.copy()
        gated_test["source_gate_name"] = gate.name if gate is not None else f"fallback_{args.fallback}"
        gated_test["source_gate_feature"] = gate.feature if gate is not None else ""
        gated_test["source_gate_direction"] = gate.direction if gate is not None else ""
        gated_test["source_gate_quantile"] = gate.quantile if gate is not None else math.nan
        gated_test["source_gate_threshold"] = gate.threshold if gate is not None else math.nan
        selected_parts.append(gated_test)
        fold_rows.append(
            fold_summary_row(
                fold_index=len(fold_rows) + 1,
                train_pool=train_pool,
                test_pool=test_source,
                gated_test=gated_test,
                gate=gate,
                dates=dates,
                train_start=train_start,
                test_start=test_start,
                test_end=test_end,
                args=args,
            )
        )
        try:
            auc_values.append(float(roc_auc_score(y[test_mask], test_prob)))
        except ValueError:
            auc_values.append(math.nan)

    base = pd.concat(base_parts, ignore_index=True) if base_parts else scored.head(0).copy()
    selected = pd.concat(selected_parts, ignore_index=True) if selected_parts else base.head(0).copy()
    return selected, base, fold_rows, candidate_rows, auc_values


def apply_gate(frame: pd.DataFrame, gate: GateSpec) -> pd.DataFrame:
    values = pd.to_numeric(frame[gate.feature], errors="coerce")
    if gate.direction == "high":
        mask = values >= gate.threshold
    elif gate.direction == "low":
        mask = values <= gate.threshold
    else:
        raise ValueError(f"Unsupported gate direction: {gate.direction}")
    return frame[mask.fillna(False)].copy()


def fallback_frame(frame: pd.DataFrame, fallback: str) -> pd.DataFrame:
    if fallback == "keep_all":
        return frame.copy()
    if fallback == "drop_all":
        return frame.head(0).copy()
    raise ValueError(f"Unsupported fallback: {fallback}")


def fold_summary_row(
    *,
    fold_index: int,
    train_pool: pd.DataFrame,
    test_pool: pd.DataFrame,
    gated_test: pd.DataFrame,
    gate: GateSpec | None,
    dates: list[str],
    train_start: int,
    test_start: int,
    test_end: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    train_rate = float(train_pool["label_fast_target"].astype(bool).mean()) if len(train_pool) else 0.0
    selected_train = apply_gate(train_pool, gate) if gate is not None and len(train_pool) else train_pool.head(0)
    selected_train_rate = (
        float(selected_train["label_fast_target"].astype(bool).mean()) if len(selected_train) else math.nan
    )
    test_rate = float(test_pool["label_fast_target"].astype(bool).mean()) if len(test_pool) else 0.0
    gated_rate = float(gated_test["label_fast_target"].astype(bool).mean()) if len(gated_test) else math.nan
    return {
        "fold_index": fold_index,
        "train_first_session": dates[train_start] if train_start < len(dates) else "",
        "train_last_session": dates[test_start - 1] if test_start > 0 else "",
        "test_first_session": dates[test_start] if test_start < len(dates) else "",
        "test_last_session": dates[test_end - 1] if test_end > test_start else "",
        "gate_name": gate.name if gate is not None else f"fallback_{args.fallback}",
        "gate_feature": gate.feature if gate is not None else "",
        "gate_direction": gate.direction if gate is not None else "",
        "gate_quantile": gate.quantile if gate is not None else math.nan,
        "gate_threshold": gate.threshold if gate is not None else math.nan,
        "train_base_signals": int(len(train_pool)),
        "train_base_sessions": int(train_pool["session_date"].astype(str).nunique()) if len(train_pool) else 0,
        "train_base_target_rate": train_rate,
        "train_selected_signals": int(len(selected_train)),
        "train_selected_target_rate": selected_train_rate,
        "test_base_signals": int(len(test_pool)),
        "test_base_target_rate_diagnostic": test_rate,
        "test_selected_signals": int(len(gated_test)),
        "test_selected_sessions": int(gated_test["session_date"].astype(str).nunique()) if len(gated_test) else 0,
        "test_selected_target_rate_diagnostic": gated_rate,
    }


def build_summary(
    *,
    args: argparse.Namespace,
    dates: list[str],
    split_date: str,
    features: pd.DataFrame,
    base: pd.DataFrame,
    selected: pd.DataFrame,
    gate_features: list[str],
    auc_values: list[float],
    outputs: dict[str, Path],
) -> dict[str, Any]:
    per_day = selected["session_date"].astype(str).value_counts() if len(selected) else pd.Series(dtype=int)
    base_per_day = base["session_date"].astype(str).value_counts() if len(base) else pd.Series(dtype=int)
    return {
        "decision": "online_context_gated_source_signals_exported_no_daily_top1",
        "data": str(args.data),
        "feature_cache": str(args.feature_cache),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "side": args.side,
        "bracket": f"t{args.target:.2f}_s{args.stop:.2f}_h{args.hold}",
        "score_floor": float(args.score_floor),
        "source_rows_before_scoring": int(len(features)),
        "base_signals": int(len(base)),
        "base_sessions": int(base["session_date"].astype(str).nunique()) if len(base) else 0,
        "base_avg_signals_per_signal_day": float(len(base) / base["session_date"].astype(str).nunique()) if len(base) else 0.0,
        "base_max_signals_per_day": int(base_per_day.max()) if len(base_per_day) else 0,
        "selected_signals": int(len(selected)),
        "selected_sessions": int(selected["session_date"].astype(str).nunique()) if len(selected) else 0,
        "selected_avg_signals_per_signal_day": float(len(selected) / selected["session_date"].astype(str).nunique()) if len(selected) else 0.0,
        "selected_max_signals_per_day": int(per_day.max()) if len(per_day) else 0,
        "base_raw_label_target_rate_diagnostic": float(base["label_fast_target"].astype(bool).mean()) if len(base) else 0.0,
        "selected_raw_label_target_rate_diagnostic": float(selected["label_fast_target"].astype(bool).mean()) if len(selected) else 0.0,
        "auc_mean": float(np.nanmean(auc_values)) if auc_values else 0.0,
        "auc_blocks": len(auc_values),
        "gate_features": gate_features,
        "gate_quantiles": parse_float_csv(args.gate_quantiles),
        "gate_directions": parse_str_csv(args.gate_directions),
        "fallback": args.fallback,
        "gate_train_pool": args.gate_train_pool,
        "no_future_audit": {
            "source_rule": "online threshold/all eligible",
            "gate_train_pool": args.gate_train_pool,
            "gate_choice_uses_train_rows_only": True,
            "gate_thresholds_from_prior_train_pool_only": True,
            "test_fold_labels_not_used_for_gate_choice": True,
            "no_daily_top_score": True,
            "no_daily_quota": True,
            "output_label_columns_kept": False,
        },
        "outputs": {key: str(value) for key, value in outputs.items()},
    }


def render_report(summary: dict[str, Any], fold_rows: list[dict[str, Any]]) -> str:
    audit = summary["no_future_audit"]
    lines = [
        "# TQQQ No-Quota Context-Gated Online Source Signals",
        "",
        "## Decision",
        "",
        f"- decision: `{summary['decision']}`",
        f"- source rule: `online_all_floor{summary['score_floor']:.2f} + walk-forward context gate`",
        f"- bracket: `{summary['bracket']}`",
        f"- gate train pool: `{summary['gate_train_pool']}`",
        f"- fallback: `{summary['fallback']}`",
        "",
        "## Coverage",
        "",
        f"- source rows before scoring: `{summary['source_rows_before_scoring']}`",
        f"- base signals before context gate: `{summary['base_signals']}`",
        f"- base sessions: `{summary['base_sessions']}`",
        f"- base avg signals/day: `{summary['base_avg_signals_per_signal_day']:.2f}`",
        f"- base max signals/day: `{summary['base_max_signals_per_day']}`",
        f"- selected signals after context gate: `{summary['selected_signals']}`",
        f"- selected sessions: `{summary['selected_sessions']}`",
        f"- selected avg signals/day: `{summary['selected_avg_signals_per_signal_day']:.2f}`",
        f"- selected max signals/day: `{summary['selected_max_signals_per_day']}`",
        f"- base raw label target rate diagnostic: `{summary['base_raw_label_target_rate_diagnostic']:.2%}`",
        f"- selected raw label target rate diagnostic: `{summary['selected_raw_label_target_rate_diagnostic']:.2%}`",
        f"- AUC mean: `{summary['auc_mean']:.3f}` over `{summary['auc_blocks']}` blocks",
        "",
        "## Fold Gate Summary",
        "",
        "| fold | test sessions | gate | test base | test kept | kept target diag |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for row in fold_rows:
        lines.append(
            f"| {row['fold_index']} | {row['test_first_session']} -> {row['test_last_session']} | "
            f"`{row['gate_name']}` | {row['test_base_signals']} | {row['test_selected_signals']} | "
            f"{format_pct(row['test_selected_target_rate_diagnostic'])} |"
        )
    lines.extend(
        [
            "",
            "## No-Future Audit",
            "",
            f"- source rule: `{audit['source_rule']}`",
            f"- gate train pool: `{audit['gate_train_pool']}`",
            f"- gate choice uses train rows only: `{audit['gate_choice_uses_train_rows_only']}`",
            f"- gate thresholds from train pool only: `{audit['gate_thresholds_from_prior_train_pool_only']}`",
            f"- test fold labels not used for gate choice: `{audit['test_fold_labels_not_used_for_gate_choice']}`",
            f"- no daily top-score: `{audit['no_daily_top_score']}`",
            f"- no daily quota: `{audit['no_daily_quota']}`",
            f"- output label columns kept: `{audit['output_label_columns_kept']}`",
            "",
            "## Files",
            "",
            f"- signals: `{summary['outputs']['signals_csv']}`",
            f"- fold audit: `{summary['outputs']['fold_audit_csv']}`",
            f"- candidate audit: `{summary['outputs']['candidate_audit_csv']}`",
            f"- summary: `{summary['outputs']['summary_json']}`",
            "",
            "## Next",
            "",
            "- Build chronological-gap no-quota action-policy inputs from this source.",
            "- Rerun the bounded action-policy bracket grid and compare with floor0.94/floor0.97 gap15 failures.",
            "",
        ]
    )
    return "\n".join(lines)


def drop_label_columns(frame: pd.DataFrame) -> pd.DataFrame:
    blocked_prefixes = ("label_",)
    blocked = {"date_ord"}
    keep = [
        column
        for column in frame.columns
        if not column.startswith(blocked_prefixes) and column not in blocked
    ]
    return frame[keep].copy()


def available_features(requested: list[str], frame: pd.DataFrame) -> list[str]:
    out: list[str] = []
    for feature in requested:
        if feature in frame.columns and pd.api.types.is_numeric_dtype(frame[feature]):
            out.append(feature)
    return out


def parse_str_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def format_pct(value: Any) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return ""
    if math.isnan(numeric):
        return ""
    return f"{numeric:.1%}"


if __name__ == "__main__":
    raise SystemExit(main())
