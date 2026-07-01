from __future__ import annotations

import argparse
import json
import sys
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
from mine_tqqq_quota_regime_ml import add_walk_forward_scores, parse_float_csv, score_floor_column  # noqa: E402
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
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_fast_resolution_online_source_floor_scan_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan live-causal online source score floors before rebuilding action-policy inputs."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--side", default="long")
    parser.add_argument("--target", type=float, default=1.00)
    parser.add_argument("--stop", type=float, default=0.30)
    parser.add_argument("--hold", type=int, default=55)
    parser.add_argument("--score-floors", default="0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.94,0.97")
    parser.add_argument("--offset-cents", default="3,4,5,6")
    parser.add_argument("--entry-timeout-bars", default="1,2,3,4")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--max-iter", type=int, default=160)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2", type=float, default=0.08)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    score_floors = parse_float_csv(args.score_floors)
    variant_count = len(parse_int_csv(args.offset_cents)) * len(parse_int_csv(args.entry_timeout_bars))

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
    scored, auc_values = add_walk_forward_scores(labeled, feature_columns, dates, score_floors, args)

    rows: list[dict[str, Any]] = []
    for floor in score_floors:
        floor_col = score_floor_column(floor)
        selected = scored[scored["wf_prob"].notna() & (scored["wf_prob"] >= scored[floor_col])].copy()
        sessions_with_signal = selected["session_date"].astype(str).nunique()
        per_day = selected["session_date"].astype(str).value_counts()
        rows.append(
            {
                "score_floor": float(floor),
                "signals": int(len(selected)),
                "signal_sessions": int(sessions_with_signal),
                "avg_signals_per_signal_day": float(len(selected) / sessions_with_signal) if sessions_with_signal else 0.0,
                "max_signals_per_day": int(per_day.max()) if len(per_day) else 0,
                "estimated_action_rows": int(len(selected) * variant_count),
                "raw_label_fast_target_rate": float(selected["label_fast_target"].astype(bool).mean()) if len(selected) else 0.0,
                "first_session": str(selected["session_date"].astype(str).min()) if len(selected) else "",
                "last_session": str(selected["session_date"].astype(str).max()) if len(selected) else "",
            }
        )

    summary = {
        "decision": "online_source_floor_scan_complete",
        "data": str(args.data),
        "feature_cache": str(args.feature_cache),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "side": args.side,
        "bracket": f"t{args.target:.2f}_s{args.stop:.2f}_h{args.hold}",
        "source_rows_before_scoring": int(len(features)),
        "variant_count_for_action_rows": int(variant_count),
        "auc_mean": float(np.nanmean(auc_values)) if auc_values else 0.0,
        "auc_blocks": len(auc_values),
        "rows": rows,
        "recommended_next_probe": recommend(rows),
    }
    csv_path = args.out_dir / "online_source_floor_scan.csv"
    json_path = args.out_dir / "online_source_floor_scan_summary.json"
    report_path = args.out_dir / "online_source_floor_scan_report.md"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    write_json(json_path, summary)
    report_path.write_text(render_report(summary, csv_path), encoding="utf-8")
    print(json.dumps(to_native({"decision": summary["decision"], "report": str(report_path), "recommended_next_probe": summary["recommended_next_probe"]}), indent=2, sort_keys=True))
    return 0


def parse_int_csv(raw: str) -> list[int]:
    return [int(float(item.strip())) for item in raw.split(",") if item.strip()]


def recommend(rows: list[dict[str, Any]]) -> dict[str, Any]:
    viable = [
        row
        for row in rows
        if 1000 <= int(row["signals"]) <= 20000 and int(row["estimated_action_rows"]) <= 320000
    ]
    if not viable:
        viable = sorted(rows, key=lambda row: abs(int(row["estimated_action_rows"]) - 250000))[:1]
    else:
        viable = sorted(viable, key=lambda row: (abs(int(row["estimated_action_rows"]) - 160000), -float(row["raw_label_fast_target_rate"])))
    return viable[0] if viable else {}


def render_report(summary: dict[str, Any], csv_path: Path) -> str:
    lines = [
        "# TQQQ Online Source Floor Scan",
        "",
        "## Summary",
        "",
        f"- decision: `{summary['decision']}`",
        f"- source rows before scoring: `{summary['source_rows_before_scoring']}`",
        f"- AUC mean: `{summary['auc_mean']:.3f}` over `{summary['auc_blocks']}` blocks",
        f"- variant count for action rows: `{summary['variant_count_for_action_rows']}`",
        f"- recommended next probe: `{summary['recommended_next_probe']}`",
        "",
        "## Floors",
        "",
        "| floor | signals | sessions | avg/day | max/day | est action rows | raw target rate |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        lines.append(
            f"| {row['score_floor']:.2f} | {row['signals']} | {row['signal_sessions']} | "
            f"{row['avg_signals_per_signal_day']:.1f} | {row['max_signals_per_day']} | "
            f"{row['estimated_action_rows']} | {row['raw_label_fast_target_rate']:.1%} |"
        )
    lines.extend(["", "## Files", "", f"- csv: `{csv_path}`", ""])
    return "\n".join(lines)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(to_native(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
