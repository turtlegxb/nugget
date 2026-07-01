from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_tqqq_limit_fill_quality import add_fill_quality_labels, add_order_derived_columns  # noqa: E402
from mine_tqqq_scalps import validation_split_date  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_Q094_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_snaplong_q094_development_plan_20260629_v1"
    / "baseline_repro/limit_order_manufacturing_ml_top_orders.csv"
)
DEFAULT_STRICT_LABELED = (
    ROOT_DIR
    / "data/research/tqqq_strict_event_fill_quality_audit_20260629_v1"
    / "limit_fill_quality_labeled_orders.csv"
)
DEFAULT_MOMENTUM_LABELED = (
    ROOT_DIR
    / "data/research/tqqq_momentum_pullback_fill_quality_audit_20260629_v1"
    / "limit_fill_quality_labeled_orders.csv"
)
DEFAULT_NOQUOTA_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_noquota_floor094_gap15_action_policy_inputs_20260629_v1"
    / "noquota_action_policy_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_positive_control_contrast_20260629_v1"

COMMON_FEATURES = [
    "minute",
    "entry_timeout_bars",
    "limit_distance_from_signal_close_cents",
    "limit_offset_cents",
    "vwap_distance_pct",
    "ema_diff_pct",
    "volume_ratio",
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
    "qqq_ret_std_15",
    "qqq_ret_std_30",
    "uvxy_session_move_pct",
    "uvxy_close_pos",
    "uvxy_prev_5_move_pct",
    "uvxy_prev_15_move_pct",
    "uvxy_ret_std_15",
    "uvxy_ret_std_30",
    "x_risk_on_session",
    "qqq_path_pre60_return_pct",
    "qqq_path_pre60_range_pct",
    "qqq_path_pre60_close_pos",
    "qqq_path_pre60_realized_vol",
    "tqqq_path_pre60_return_pct",
    "tqqq_path_pre60_range_pct",
    "tqqq_path_pre60_close_pos",
    "tqqq_path_pre60_realized_vol",
    "uvxy_path_pre60_return_pct",
    "uvxy_path_pre60_range_pct",
    "uvxy_path_pre60_close_pos",
    "uvxy_path_pre60_realized_vol",
    "x_path_pre60_risk_on_pct",
    "x_path_tqqq_pre60_beta_residual_pct",
]
HORIZONS = [3, 5, 10, 20, 45]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnostic positive-control contrast for TQQQ limit-entry research. "
            "This compares q0.94 weak-time clean baseline orders with failed no-quota sources "
            "using signal-time/context features and post-fill path labels. It does not select "
            "a tradable candidate."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--q094-orders", type=Path, default=DEFAULT_Q094_ORDERS)
    parser.add_argument("--strict-labeled", type=Path, default=DEFAULT_STRICT_LABELED)
    parser.add_argument("--momentum-labeled", type=Path, default=DEFAULT_MOMENTUM_LABELED)
    parser.add_argument("--noquota-orders", type=Path, default=DEFAULT_NOQUOTA_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--stress-cents", type=float, default=5.0)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sources: list[pd.DataFrame] = []

    q094_raw = pd.read_csv(args.q094_orders)
    q094_raw = apply_weak_time_veto(q094_raw)
    q094_labeled = ensure_fill_quality_labels(q094_raw, sessions, args)
    q094_labeled["source"] = "q094_weak_time"
    q094_labeled.to_csv(args.out_dir / "q094_weak_time_fill_quality_labeled_orders.csv", index=False)
    sources.append(q094_labeled)

    strict = pd.read_csv(args.strict_labeled)
    strict["source"] = "strict_reversal"
    sources.append(strict)

    momentum = pd.read_csv(args.momentum_labeled)
    momentum["source"] = "momentum_pullback"
    sources.append(momentum)

    noquota_raw = pd.read_csv(args.noquota_orders)
    noquota_labeled = ensure_fill_quality_labels(noquota_raw, sessions, args)
    noquota_labeled["source"] = "noquota_floor094_gap15"
    noquota_labeled.to_csv(args.out_dir / "noquota_floor094_gap15_fill_quality_labeled_orders.csv", index=False)
    sources.append(noquota_labeled)

    combined = pd.concat([normalize_source(frame) for frame in sources], ignore_index=True, sort=False)
    combined["session_date"] = combined["session_date"].astype(str)
    combined["scope"] = combined["session_date"].map(lambda value: scope_for_session(value, split_date))
    combined["is_recent"] = combined["session_date"].map(lambda value: date.fromisoformat(value) >= recent_start)
    combined["time_bucket"] = combined["minute"].map(time_bucket)
    combined["weak_time_vetoed"] = combined["minute"].map(is_weak_time_minute)
    combined_path = args.out_dir / "positive_control_combined_labeled_orders.csv"
    combined.to_csv(combined_path, index=False)

    source_summary = build_source_summary(combined)
    source_summary_path = args.out_dir / "positive_control_source_summary.csv"
    source_summary.to_csv(source_summary_path, index=False)

    fill_path_summary = build_fill_path_summary(combined)
    fill_path_path = args.out_dir / "positive_control_fill_path_by_source_horizon.csv"
    fill_path_summary.to_csv(fill_path_path, index=False)

    feature_contrast = build_feature_contrast(combined, split_date)
    feature_contrast_path = args.out_dir / "positive_control_feature_contrast.csv"
    feature_contrast.to_csv(feature_contrast_path, index=False)

    feature_edges = build_feature_quality_edges(combined)
    feature_edges_path = args.out_dir / "positive_control_feature_quality_edges.csv"
    feature_edges.to_csv(feature_edges_path, index=False)

    bucket_summary = build_bucket_summary(combined)
    bucket_summary_path = args.out_dir / "positive_control_bucket_summary.csv"
    bucket_summary.to_csv(bucket_summary_path, index=False)

    motif_summary = build_group_summary(combined, ["source", "scope", "motif"])
    motif_summary_path = args.out_dir / "positive_control_motif_summary.csv"
    motif_summary.to_csv(motif_summary_path, index=False)

    summary = {
        "data": str(args.data),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "sources": {
            "q094_weak_time": {
                "source_orders": str(args.q094_orders),
                "labeled_orders": str(args.out_dir / "q094_weak_time_fill_quality_labeled_orders.csv"),
                "rows": int(len(q094_labeled)),
            },
            "strict_reversal": {
                "labeled_orders": str(args.strict_labeled),
                "rows": int(len(strict)),
            },
            "momentum_pullback": {
                "labeled_orders": str(args.momentum_labeled),
                "rows": int(len(momentum)),
            },
            "noquota_floor094_gap15": {
                "source_orders": str(args.noquota_orders),
                "labeled_orders": str(args.out_dir / "noquota_floor094_gap15_fill_quality_labeled_orders.csv"),
                "rows": int(len(noquota_labeled)),
            },
        },
        "audit": {
            "diagnostic_only": True,
            "does_not_promote_candidate": True,
            "validation_used_for_contrast_not_selection": True,
            "q094_weak_time_filter_uses_signal_minute_only": True,
            "fill_search_starts_signal_index_plus_one": True,
            "daily_best_score_or_quota_added_by_this_script": False,
        },
        "outputs": {
            "combined_labeled_orders": str(combined_path),
            "source_summary": str(source_summary_path),
            "fill_path_summary": str(fill_path_path),
            "feature_contrast": str(feature_contrast_path),
            "feature_quality_edges": str(feature_edges_path),
            "bucket_summary": str(bucket_summary_path),
            "motif_summary": str(motif_summary_path),
            "summary_json": str(args.out_dir / "positive_control_contrast_summary.json"),
            "report": str(args.out_dir / "positive_control_contrast_report.md"),
        },
    }
    summary_path = args.out_dir / "positive_control_contrast_summary.json"
    report_path = args.out_dir / "positive_control_contrast_report.md"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(
        write_report(summary, source_summary, fill_path_summary, feature_contrast, feature_edges, bucket_summary),
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, ensure_ascii=False))
    return 0


def ensure_fill_quality_labels(frame: pd.DataFrame, sessions: dict[str, Any], args: argparse.Namespace) -> pd.DataFrame:
    out = frame.copy()
    out["session_date"] = out["session_date"].astype(str)
    out = out[out["session_date"].isin(set(str(value) for value in sessions))].copy()
    out = add_order_derived_columns(out)
    if "filled" in out.columns and "h3_stressed_net_per_share" in out.columns:
        return out.reset_index(drop=True)
    return add_fill_quality_labels(out.reset_index(drop=True), sessions, HORIZONS, args)


def apply_weak_time_veto(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["minute"] = pd.to_numeric(out["minute"], errors="coerce")
    weak = out["minute"].map(is_weak_time_minute)
    return out[~weak.fillna(True)].sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def normalize_source(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in ["minute", "entry_timeout_bars", "limit_price", "signal_index"]:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    if "filled" in out.columns:
        out["filled"] = out["filled"].astype(bool)
    for column in COMMON_FEATURES:
        if column not in out.columns:
            out[column] = math.nan
    for horizon in HORIZONS:
        for suffix in [
            "net_per_share",
            "stressed_net_per_share",
            "mfe_per_share",
            "mae_per_share",
            "mfe_mae_ratio",
        ]:
            column = f"h{horizon}_{suffix}"
            if column not in out.columns:
                out[column] = 0.0
        win_col = f"h{horizon}_win"
        if win_col not in out.columns:
            out[win_col] = False
    keep = [
        "source",
        "session_date",
        "signal_time",
        "signal_index",
        "minute",
        "motif",
        "variant",
        "base_key",
        "side",
        "limit_price",
        "entry_timeout_bars",
        "filled",
        "fill_outcome",
        "fill_index",
        "fill_time",
        "fill_wait_bars",
        "fill_price",
        "signal_to_fill_discount_cents",
        "fill_bar_close_net_per_share",
        "nofill_signal_close_h10_net_per_share",
        "nofill_signal_close_h20_net_per_share",
        *COMMON_FEATURES,
    ]
    for horizon in HORIZONS:
        keep.extend(
            [
                f"h{horizon}_net_per_share",
                f"h{horizon}_stressed_net_per_share",
                f"h{horizon}_win",
                f"h{horizon}_mfe_per_share",
                f"h{horizon}_mae_per_share",
                f"h{horizon}_mfe_mae_ratio",
            ]
        )
    unique_keep = list(dict.fromkeys(column for column in keep if column in out.columns))
    return out[unique_keep].copy()


def build_source_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (source, scope), group in frame.groupby(["source", "scope"], sort=True):
        row = base_order_metrics(group, source=source, scope=scope)
        for horizon in HORIZONS:
            row.update(horizon_metrics(group, horizon, prefix=f"h{horizon}"))
        rows.append(row)
    for source, group in frame[frame["is_recent"].astype(bool)].groupby("source", sort=True):
        row = base_order_metrics(group, source=source, scope="recent")
        for horizon in HORIZONS:
            row.update(horizon_metrics(group, horizon, prefix=f"h{horizon}"))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["source", "scope"]).reset_index(drop=True)


def build_fill_path_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (source, scope), group in frame.groupby(["source", "scope"], sort=True):
        for horizon in HORIZONS:
            row = {"source": source, "scope": scope, "horizon": horizon}
            row.update(base_order_metrics(group))
            row.update(horizon_metrics(group, horizon))
            rows.append(row)
    for source, group in frame[frame["is_recent"].astype(bool)].groupby("source", sort=True):
        for horizon in HORIZONS:
            row = {"source": source, "scope": "recent", "horizon": horizon}
            row.update(base_order_metrics(group))
            row.update(horizon_metrics(group, horizon))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["source", "scope", "horizon"]).reset_index(drop=True)


def build_feature_contrast(frame: pd.DataFrame, split_date: str) -> pd.DataFrame:
    validation = frame[(frame["session_date"] >= split_date) & frame["filled"].astype(bool)].copy()
    baseline = validation[validation["source"].eq("q094_weak_time")]
    rows: list[dict[str, Any]] = []
    for feature in available_numeric_features(validation):
        base_values = numeric_series(baseline, feature)
        if len(base_values) < 5:
            continue
        q25 = float(base_values.quantile(0.25))
        q75 = float(base_values.quantile(0.75))
        base_mean = float(base_values.mean())
        base_std = float(base_values.std(ddof=0))
        for source, group in validation.groupby("source", sort=True):
            if source == "q094_weak_time":
                continue
            values = numeric_series(group, feature)
            if len(values) < 5:
                continue
            source_std = float(values.std(ddof=0))
            pooled = math.sqrt((base_std**2 + source_std**2) / 2.0)
            rows.append(
                {
                    "source": source,
                    "feature": feature,
                    "q094_count": int(len(base_values)),
                    "source_count": int(len(values)),
                    "q094_mean": round(base_mean, 8),
                    "source_mean": round(float(values.mean()), 8),
                    "mean_delta_source_minus_q094": round(float(values.mean()) - base_mean, 8),
                    "standardized_delta": round((float(values.mean()) - base_mean) / pooled, 6) if pooled > 0 else 0.0,
                    "q094_median": round(float(base_values.median()), 8),
                    "source_median": round(float(values.median()), 8),
                    "q094_iqr_low": round(q25, 8),
                    "q094_iqr_high": round(q75, 8),
                    "source_in_q094_iqr_rate": round(float(((values >= q25) & (values <= q75)).mean()), 6),
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values(["source", "standardized_delta"], key=lambda col: col.abs() if col.name == "standardized_delta" else col, ascending=[True, False])
        .reset_index(drop=True)
    )


def build_feature_quality_edges(frame: pd.DataFrame) -> pd.DataFrame:
    validation = frame[(frame["scope"].eq("validation")) & frame["filled"].astype(bool)].copy()
    rows: list[dict[str, Any]] = []
    for source, group in validation.groupby("source", sort=True):
        for horizon in (3, 20, 45):
            win_col = f"h{horizon}_win"
            winners = group[group[win_col].astype(bool)]
            losers = group[~group[win_col].astype(bool)]
            if len(winners) < 5 or len(losers) < 5:
                continue
            for feature in available_numeric_features(group):
                win_values = numeric_series(winners, feature)
                loss_values = numeric_series(losers, feature)
                if len(win_values) < 5 or len(loss_values) < 5:
                    continue
                pooled = math.sqrt((float(win_values.std(ddof=0)) ** 2 + float(loss_values.std(ddof=0)) ** 2) / 2.0)
                delta = float(win_values.mean()) - float(loss_values.mean())
                rows.append(
                    {
                        "source": source,
                        "horizon": horizon,
                        "feature": feature,
                        "winner_count": int(len(win_values)),
                        "loser_count": int(len(loss_values)),
                        "winner_mean": round(float(win_values.mean()), 8),
                        "loser_mean": round(float(loss_values.mean()), 8),
                        "winner_minus_loser": round(delta, 8),
                        "standardized_edge": round(delta / pooled, 6) if pooled > 0 else 0.0,
                    }
                )
    return (
        pd.DataFrame(rows)
        .sort_values(["source", "horizon", "standardized_edge"], key=lambda col: col.abs() if col.name == "standardized_edge" else col, ascending=[True, True, False])
        .reset_index(drop=True)
    )


def build_bucket_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return build_group_summary(frame, ["source", "scope", "time_bucket"])


def build_group_summary(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in frame.groupby(group_cols, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update(base_order_metrics(group))
        row.update(horizon_metrics(group, 3, prefix="h3"))
        row.update(horizon_metrics(group, 20, prefix="h20"))
        row.update(horizon_metrics(group, 45, prefix="h45"))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)


def base_order_metrics(group: pd.DataFrame, **extra: Any) -> dict[str, Any]:
    filled = group[group["filled"].astype(bool)]
    row = {
        **extra,
        "orders": int(len(group)),
        "signal_groups": int(group.groupby(["session_date", "signal_index"], dropna=False).ngroups) if len(group) else 0,
        "filled": int(len(filled)),
        "fill_rate": round(float(group["filled"].astype(bool).mean()), 6) if len(group) else 0.0,
        "avg_fill_wait_bars": round(float(pd.to_numeric(filled.get("fill_wait_bars"), errors="coerce").mean()), 6)
        if len(filled)
        else 0.0,
    }
    return row


def horizon_metrics(group: pd.DataFrame, horizon: int, prefix: str = "") -> dict[str, Any]:
    filled = group[group["filled"].astype(bool)]
    prefix = f"{prefix}_" if prefix else ""
    if filled.empty:
        return {
            f"{prefix}win_rate": 0.0,
            f"{prefix}avg_stressed_net_per_fill": 0.0,
            f"{prefix}median_stressed_net_per_fill": 0.0,
            f"{prefix}total_stressed_net_per_share": 0.0,
            f"{prefix}avg_mfe": 0.0,
            f"{prefix}avg_mae": 0.0,
            f"{prefix}avg_mfe_mae_ratio": 0.0,
        }
    net = pd.to_numeric(filled[f"h{horizon}_stressed_net_per_share"], errors="coerce")
    mfe = pd.to_numeric(filled[f"h{horizon}_mfe_per_share"], errors="coerce")
    mae = pd.to_numeric(filled[f"h{horizon}_mae_per_share"], errors="coerce")
    ratio = pd.to_numeric(filled[f"h{horizon}_mfe_mae_ratio"], errors="coerce").replace(999.0, math.nan)
    return {
        f"{prefix}win_rate": round(float(filled[f"h{horizon}_win"].astype(bool).mean()), 6),
        f"{prefix}avg_stressed_net_per_fill": round(float(net.mean()), 6),
        f"{prefix}median_stressed_net_per_fill": round(float(net.median()), 6),
        f"{prefix}total_stressed_net_per_share": round(float(net.sum()), 6),
        f"{prefix}avg_mfe": round(float(mfe.mean()), 6),
        f"{prefix}avg_mae": round(float(mae.mean()), 6),
        f"{prefix}avg_mfe_mae_ratio": round(float(ratio.mean()) if ratio.notna().any() else 0.0, 6),
    }


def available_numeric_features(frame: pd.DataFrame) -> list[str]:
    return [feature for feature in COMMON_FEATURES if feature in frame.columns and numeric_series(frame, feature).notna().sum() >= 10]


def numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce").dropna()


def scope_for_session(session_date: str, split_date: str) -> str:
    return "validation" if session_date >= split_date else "train"


def is_weak_time_minute(value: Any) -> bool:
    if pd.isna(value):
        return True
    minute = float(value)
    return (690 <= minute < 720) or (780 <= minute < 810) or (840 <= minute < 870) or minute >= 900


def time_bucket(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    minute = int(float(value))
    if minute < 570:
        return "pre-09:30"
    if minute >= 960:
        return "post-16:00"
    start = (minute // 30) * 30
    end = start + 30
    return f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"


def write_report(
    summary: dict[str, Any],
    source_summary: pd.DataFrame,
    fill_path_summary: pd.DataFrame,
    feature_contrast: pd.DataFrame,
    feature_edges: pd.DataFrame,
    bucket_summary: pd.DataFrame,
) -> str:
    validation = source_summary[source_summary["scope"].eq("validation")].copy()
    recent = source_summary[source_summary["scope"].eq("recent")].copy()
    strict_top = top_feature_rows(feature_contrast, "strict_reversal")
    momentum_top = top_feature_rows(feature_contrast, "momentum_pullback")
    noquota_top = top_feature_rows(feature_contrast, "noquota_floor094_gap15")
    lines = [
        "# TQQQ Positive-Control Contrast",
        "",
        "## Purpose",
        "",
        "Diagnostic only: compare q0.94 weak-time clean baseline orders with failed no-quota sources.",
        "Validation rows are used here for explanation, not for selecting a new tradable rule.",
        "",
        "## Audit",
        "",
        f"- split date: `{summary['split_date']}`",
        f"- recent start: `{summary['recent_start']}`",
        "- q0.94 weak-time filter uses signal-minute only",
        "- fill search starts from `signal_index + 1`",
        "- no daily best-score or daily quota is added by this script",
        "",
        "## Validation Source Summary",
        "",
        markdown_table(
            validation,
            [
                "source",
                "orders",
                "filled",
                "fill_rate",
                "h3_win_rate",
                "h3_avg_stressed_net_per_fill",
                "h20_win_rate",
                "h20_avg_stressed_net_per_fill",
                "h45_win_rate",
                "h45_avg_stressed_net_per_fill",
            ],
        ),
        "",
        "## Recent Source Summary",
        "",
        markdown_table(
            recent,
            [
                "source",
                "orders",
                "filled",
                "fill_rate",
                "h3_win_rate",
                "h3_avg_stressed_net_per_fill",
                "h20_win_rate",
                "h20_avg_stressed_net_per_fill",
                "h45_win_rate",
                "h45_avg_stressed_net_per_fill",
            ],
        ),
        "",
        "## Largest Validation Feature Gaps vs q0.94",
        "",
        "Strict reversal:",
        "",
        markdown_table(strict_top, ["feature", "standardized_delta", "q094_median", "source_median", "source_in_q094_iqr_rate"]),
        "",
        "Momentum pullback:",
        "",
        markdown_table(momentum_top, ["feature", "standardized_delta", "q094_median", "source_median", "source_in_q094_iqr_rate"]),
        "",
        "No-quota floor0.94 gap15:",
        "",
        markdown_table(noquota_top, ["feature", "standardized_delta", "q094_median", "source_median", "source_in_q094_iqr_rate"]),
        "",
        "## Strongest Within-Source Quality Edges",
        "",
        "q0.94 weak-time h3:",
        "",
        markdown_table(
            top_edge_rows(feature_edges, "q094_weak_time", 3),
            ["feature", "winner_count", "loser_count", "standardized_edge", "winner_mean", "loser_mean"],
        ),
        "",
        "strict reversal h3:",
        "",
        markdown_table(
            top_edge_rows(feature_edges, "strict_reversal", 3),
            ["feature", "winner_count", "loser_count", "standardized_edge", "winner_mean", "loser_mean"],
        ),
        "",
        "momentum pullback h3:",
        "",
        markdown_table(
            top_edge_rows(feature_edges, "momentum_pullback", 3),
            ["feature", "winner_count", "loser_count", "standardized_edge", "winner_mean", "loser_mean"],
        ),
        "",
        "no-quota floor0.94 gap15 h3:",
        "",
        markdown_table(
            top_edge_rows(feature_edges, "noquota_floor094_gap15", 3),
            ["feature", "winner_count", "loser_count", "standardized_edge", "winner_mean", "loser_mean"],
        ),
        "",
        "## Time Buckets",
        "",
        markdown_table(
            bucket_summary[bucket_summary["scope"].eq("validation")].head(80),
            ["source", "time_bucket", "orders", "filled", "fill_rate", "h3_win_rate", "h3_avg_stressed_net_per_fill", "h45_win_rate", "h45_avg_stressed_net_per_fill"],
        ),
        "",
        "## Outputs",
        "",
    ]
    for key, value in summary["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    return "\n".join(lines)


def top_feature_rows(frame: pd.DataFrame, source: str, n: int = 12) -> pd.DataFrame:
    if frame.empty:
        return frame
    data = frame[frame["source"].eq(source)].copy()
    if data.empty:
        return data
    return data.reindex(data["standardized_delta"].abs().sort_values(ascending=False).index).head(n)


def top_edge_rows(frame: pd.DataFrame, source: str, horizon: int, n: int = 12) -> pd.DataFrame:
    if frame.empty:
        return frame
    data = frame[frame["source"].eq(source) & frame["horizon"].eq(horizon)].copy()
    if data.empty:
        return data
    return data.reindex(data["standardized_edge"].abs().sort_values(ascending=False).index).head(n)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    existing = [column for column in columns if column in frame.columns]
    if frame.empty or not existing:
        return "_empty_"
    data = frame[existing].copy()
    header = "| " + " | ".join(existing) + " |"
    sep = "| " + " | ".join(["---"] * len(existing)) + " |"
    rows = [header, sep]
    for record in data.to_dict("records"):
        rows.append("| " + " | ".join(format_value(record.get(column)) for column in existing) + " |")
    return "\n".join(rows)


def format_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        if abs(value) < 10:
            return f"{value:.6f}".rstrip("0").rstrip(".")
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
