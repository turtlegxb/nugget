from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_aux_ml import model_feature_columns  # noqa: E402
from mine_tqqq_quota_regime_ml import add_walk_forward_scores, score_floor_column  # noqa: E402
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
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_fast_resolution_online_source_ext_floor055_20260629_v1"

BASE_OUTPUT_COLUMNS = [
    "session_date",
    "signal_time",
    "entry_time",
    "signal_index",
    "entry_index",
    "minute",
    "entry",
    "open",
    "high",
    "low",
    "close",
    "side",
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
    "qqq_ret_std_15",
    "qqq_ret_std_30",
    "spy_prev_15_move_pct",
    "spy_ret_std_30",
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
    "wf_prob",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export live-causal online-threshold source signals from the extended fast-resolution model cache."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--side", default="long")
    parser.add_argument("--target", type=float, default=1.00)
    parser.add_argument("--stop", type=float, default=0.30)
    parser.add_argument("--hold", type=int, default=55)
    parser.add_argument("--score-floor", type=float, default=0.55)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--max-iter", type=int, default=160)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2", type=float, default=0.08)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--keep-labels", action="store_true")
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
    scored, auc_values = add_walk_forward_scores(labeled, feature_columns, dates, [args.score_floor], args)

    floor_col = score_floor_column(args.score_floor)
    selected = scored[scored["wf_prob"].notna() & (scored["wf_prob"] >= scored[floor_col])].copy()
    selected = selected.sort_values(["session_date", "entry_index", "wf_prob"], ascending=[True, True, False])
    selected["motif"] = "fast_resolution_online_noquota_ext"
    selected["variant"] = "hgb_target_all_floor_hits"
    selected["selection"] = f"online_all_floor{args.score_floor:.2f}"
    selected["bracket"] = f"t{args.target:.2f}_s{args.stop:.2f}_h{args.hold}"
    selected["source_is_live_causal_intraday"] = True
    selected["source_selection_rule"] = "wf_prob >= train-fold score floor at signal time; no daily top1 quota"

    output = selected if args.keep_labels else drop_label_columns(selected)
    output_cols = compact_columns(output, floor_col)
    output = output[output_cols].copy()

    signals_path = args.out_dir / "online_source_signals_label_free.csv"
    summary_path = args.out_dir / "online_source_signal_summary.json"
    report_path = args.out_dir / "online_source_signal_report.md"
    output.to_csv(signals_path, index=False)
    summary = {
        "decision": "online_threshold_source_signals_exported_no_daily_top1",
        "data": str(args.data),
        "feature_cache": str(args.feature_cache),
        "signals_csv": str(signals_path),
        "report": str(report_path),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "side": args.side,
        "bracket": f"t{args.target:.2f}_s{args.stop:.2f}_h{args.hold}",
        "score_floor": args.score_floor,
        "source_rows_before_scoring": int(len(features)),
        "selected_signals": int(len(output)),
        "selected_sessions": int(output["session_date"].astype(str).nunique()) if len(output) else 0,
        "max_signals_per_day": int(output["session_date"].astype(str).value_counts().max()) if len(output) else 0,
        "avg_signals_per_signal_day": float(len(output) / output["session_date"].astype(str).nunique()) if len(output) else 0.0,
        "auc_mean": float(np.nanmean(auc_values)) if auc_values else 0.0,
        "auc_blocks": len(auc_values),
        "label_columns_kept": bool(args.keep_labels),
        "output_columns": len(output.columns),
        "rule": "online threshold/all-eligible; no daily best-score quota",
    }
    write_json(summary_path, summary)
    report_path.write_text(render_report(summary), encoding="utf-8")
    print(json.dumps(to_native({"decision": summary["decision"], "signals": summary["selected_signals"], "sessions": summary["selected_sessions"], "report": str(report_path)}), indent=2, sort_keys=True))
    return 0


def drop_label_columns(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[[column for column in frame.columns if not column.startswith("label_")]].copy()


def compact_columns(frame: pd.DataFrame, floor_col: str) -> list[str]:
    extras = [
        floor_col,
        "motif",
        "variant",
        "selection",
        "bracket",
        "source_is_live_causal_intraday",
        "source_selection_rule",
    ]
    columns: list[str] = []
    for column in [*BASE_OUTPUT_COLUMNS, *extras]:
        if column in frame.columns and column not in columns:
            columns.append(column)
    return columns


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# TQQQ Fast-Resolution Online Source Signals",
        "",
        "## Decision",
        "",
        f"- decision: `{summary['decision']}`",
        f"- rule: `{summary['rule']}`",
        f"- bracket: `{summary['bracket']}`",
        f"- score floor: `{summary['score_floor']}`",
        "",
        "## Coverage",
        "",
        f"- sessions: `{summary['first_session']}` -> `{summary['last_session']}` ({summary['sessions']})",
        f"- source rows before scoring: `{summary['source_rows_before_scoring']}`",
        f"- selected signals: `{summary['selected_signals']}`",
        f"- selected sessions: `{summary['selected_sessions']}`",
        f"- avg signals per signal day: `{summary['avg_signals_per_signal_day']:.2f}`",
        f"- max signals per day: `{summary['max_signals_per_day']}`",
        f"- AUC mean: `{summary['auc_mean']:.3f}` over `{summary['auc_blocks']}` blocks",
        f"- label columns kept: `{summary['label_columns_kept']}`",
        "",
        "## Files",
        "",
        f"- signals: `{summary['signals_csv']}`",
        "",
        "## Next",
        "",
        "- Build a bounded action universe from this causal source stream.",
        "- Rerun q0.27-style action-policy training and fill stress on that new universe.",
        "",
    ]
    return "\n".join(lines)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(to_native(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
