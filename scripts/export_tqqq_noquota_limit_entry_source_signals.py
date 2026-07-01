from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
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
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_limit_order_manufacturing_ml import ExitSpec, add_path_labels  # noqa: E402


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
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_noquota_limitlabel_source_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export no-daily-quota source signals from a walk-forward model trained on "
            "fixed limit-entry short-hold path labels."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--side", default="long")
    parser.add_argument("--limit-offset-cents", type=int, default=3)
    parser.add_argument("--entry-timeout-bars", type=int, default=2)
    parser.add_argument("--target", type=float, default=0.35)
    parser.add_argument("--stop", type=float, default=0.25)
    parser.add_argument("--hold", type=int, default=15)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--label-exit-adverse-per-share", type=float, default=0.05)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--score-floors", default="0.94")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--max-iter", type=int, default=160)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2", type=float, default=0.08)
    parser.add_argument("--keep-labels", action="store_true")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    split_date = validation_split_date(sessions)
    score_floors = parse_float_csv(args.score_floors)

    features = pd.read_csv(args.feature_cache)
    features["session_date"] = features["session_date"].astype(str)
    features = features[features["side"].astype(str).eq(args.side)].copy()
    features["date_ord"] = features["session_date"].map(date_ord)
    features = features.dropna(subset=["date_ord"]).reset_index(drop=True)
    features["date_ord"] = features["date_ord"].astype(int)
    feature_columns = model_feature_columns(features)

    source_orders = build_source_orders(features, args)
    exit_spec = ExitSpec(
        target_per_share=float(args.target),
        stop_per_share=float(args.stop),
        max_hold_minutes=int(args.hold),
        failure_exit_minutes=0,
        failure_min_favorable=0.0,
        lock_trigger=0.0,
        lock_profit=0.0,
        trail_start=0.0,
        trail_distance=0.0,
    )
    labeled = add_path_labels(source_orders, sessions, exit_spec, args)
    scored, auc_values = add_walk_forward_scores(labeled, feature_columns, dates, score_floors, args)

    selected_frames: list[pd.DataFrame] = []
    floor_summaries: list[dict[str, Any]] = []
    for score_floor in score_floors:
        floor_col = score_floor_column(score_floor)
        selected = scored[scored["wf_prob"].notna() & (scored["wf_prob"] >= scored[floor_col])].copy()
        selected = selected.sort_values(["session_date", "signal_index", "wf_prob"], ascending=[True, True, False])
        selected["motif"] = "fast_resolution_online_limitlabel"
        selected["variant"] = "hgb_limit_entry_label_all_floor_hits"
        selected["selection"] = selection_name(score_floor)
        selected["bracket"] = source_bracket(args)
        selected["source_score_floor"] = float(score_floor)
        selected["source_is_live_causal_intraday"] = True
        selected["source_selection_rule"] = (
            "wf_prob >= train-fold score floor at signal time; fixed limit-entry label; "
            "no same-day top-score ranking; no daily quota"
        )
        selected["source_limit_offset_cents"] = int(args.limit_offset_cents)
        selected["source_entry_timeout_bars"] = int(args.entry_timeout_bars)
        selected["source_target_per_share"] = float(args.target)
        selected["source_stop_per_share"] = float(args.stop)
        selected["source_max_hold_minutes"] = int(args.hold)
        selected["source_fill_through_cents"] = float(args.fill_through_cents)
        selected["source_label_exit_adverse_per_share"] = float(args.label_exit_adverse_per_share)
        selected_frames.append(selected)
        floor_summaries.append(summarize_floor(selected, score_floor))

    output = pd.concat(selected_frames, ignore_index=True) if selected_frames else scored.head(0).copy()
    if not args.keep_labels:
        output = drop_research_only_columns(output)
    output = ordered_output_columns(output)

    signals_path = args.out_dir / "online_limitlabel_source_signals_label_free.csv"
    summary_path = args.out_dir / "online_limitlabel_source_summary.json"
    report_path = args.out_dir / "online_limitlabel_source_report.md"
    output.to_csv(signals_path, index=False)

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "decision": "noquota_limit_entry_label_source_signals_exported",
        "data": str(args.data),
        "feature_cache": str(args.feature_cache),
        "signals_csv": str(signals_path),
        "summary_json": str(summary_path),
        "report": str(report_path),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "side": args.side,
        "source_bracket": source_bracket(args),
        "limit_offset_cents": int(args.limit_offset_cents),
        "entry_timeout_bars": int(args.entry_timeout_bars),
        "target_per_share": float(args.target),
        "stop_per_share": float(args.stop),
        "max_hold_minutes": int(args.hold),
        "fill_through_cents": float(args.fill_through_cents),
        "label_exit_adverse_per_share": float(args.label_exit_adverse_per_share),
        "commission_per_share_side": float(args.commission_per_share_side),
        "score_floors": score_floors,
        "source_rows_before_scoring": int(len(features)),
        "model_features": len(feature_columns),
        "selected_signal_rows": int(len(output)),
        "auc_mean": float(np.nanmean(auc_values)) if auc_values else 0.0,
        "auc_blocks": len(auc_values),
        "label_summary": label_summary(labeled),
        "floor_summaries": floor_summaries,
        "label_columns_kept": bool(args.keep_labels),
        "output_columns": len(output.columns),
        "no_future_audit": {
            "limit_price_from_signal_close_known_after_signal_bar_close": True,
            "fill_search_starts_signal_index_plus_one": True,
            "walk_forward_train_before_test": True,
            "score_thresholds_from_train_fold_quantiles_only": True,
            "no_daily_top_score": True,
            "no_daily_quota": True,
            "premarket_and_extended_features_as_of_before_rth_decision": True,
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(render_report(summary), encoding="utf-8")
    print(
        json.dumps(
            to_native(
                {
                    "decision": summary["decision"],
                    "source_rows": summary["source_rows_before_scoring"],
                    "selected_signal_rows": summary["selected_signal_rows"],
                    "auc_mean": summary["auc_mean"],
                    "report": str(report_path),
                }
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def build_source_orders(features: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = features.copy()
    close = pd.to_numeric(out["close"], errors="raise")
    offset = float(args.limit_offset_cents) / 100.0
    out["limit_price"] = (close - offset).map(round_cent)
    out["entry_timeout_bars"] = int(args.entry_timeout_bars)
    out["motif"] = "fast_resolution_online_limitlabel"
    out["variant"] = (
        f"limit_label_off{int(args.limit_offset_cents):02d}c_"
        f"to{int(args.entry_timeout_bars)}"
    )
    out["base_key"] = (
        "fast_resolution_online_limitlabel|"
        f"{args.side}|off{int(args.limit_offset_cents):02d}c_to{int(args.entry_timeout_bars)}|"
        f"{source_bracket(args)}"
    )
    return out


def label_summary(labeled: pd.DataFrame) -> dict[str, Any]:
    filled = labeled[labeled["label_filled"].astype(bool)].copy()
    stressed_net = pd.to_numeric(labeled["label_stressed_net_per_share"], errors="coerce")
    return {
        "rows": int(len(labeled)),
        "filled": int(labeled["label_filled"].sum()),
        "fill_rate": float(labeled["label_filled"].mean()) if len(labeled) else 0.0,
        "label_win": int(labeled["label_win"].sum()),
        "label_win_rate_all": float(labeled["label_win"].mean()) if len(labeled) else 0.0,
        "label_win_rate_filled": float(filled["label_win"].mean()) if len(filled) else 0.0,
        "avg_net_per_share_all": float(pd.to_numeric(labeled["label_net_per_share"], errors="coerce").mean()),
        "avg_net_per_share_filled": (
            float(pd.to_numeric(filled["label_net_per_share"], errors="coerce").mean()) if len(filled) else 0.0
        ),
        "avg_stressed_net_per_share_all": float(stressed_net.mean()),
        "avg_stressed_net_per_share_filled": (
            float(pd.to_numeric(filled["label_stressed_net_per_share"], errors="coerce").mean()) if len(filled) else 0.0
        ),
    }


def summarize_floor(selected: pd.DataFrame, score_floor: float) -> dict[str, Any]:
    per_day = selected["session_date"].astype(str).value_counts()
    return {
        "score_floor": float(score_floor),
        "selection": selection_name(score_floor),
        "selected_signals": int(len(selected)),
        "selected_sessions": int(selected["session_date"].astype(str).nunique()) if len(selected) else 0,
        "max_signals_per_day": int(per_day.max()) if len(per_day) else 0,
        "avg_signals_per_signal_day": float(len(selected) / selected["session_date"].astype(str).nunique())
        if len(selected)
        else 0.0,
        "raw_selected_label_win_rate": float(selected["label_win"].mean()) if len(selected) else 0.0,
        "raw_selected_fill_rate": float(selected["label_filled"].mean()) if len(selected) else 0.0,
    }


def drop_research_only_columns(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [
        column
        for column in frame.columns
        if not column.startswith("label_")
        and column not in {"date_ord"}
        and not column.startswith("_")
    ]
    return frame[keep].copy()


def ordered_output_columns(frame: pd.DataFrame) -> pd.DataFrame:
    priority = [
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
        "limit_price",
        "entry_timeout_bars",
        "wf_prob",
        "motif",
        "variant",
        "base_key",
        "selection",
        "bracket",
        "source_score_floor",
        "source_is_live_causal_intraday",
        "source_selection_rule",
        "source_limit_offset_cents",
        "source_entry_timeout_bars",
        "source_target_per_share",
        "source_stop_per_share",
        "source_max_hold_minutes",
        "source_fill_through_cents",
        "source_label_exit_adverse_per_share",
    ]
    columns: list[str] = []
    for column in priority:
        if column in frame.columns and column not in columns:
            columns.append(column)
    for column in frame.columns:
        if column not in columns:
            columns.append(column)
    return frame[columns].copy()


def source_bracket(args: argparse.Namespace) -> str:
    return (
        f"t{float(args.target):.2f}_s{float(args.stop):.2f}_h{int(args.hold)}_"
        f"lim{int(args.limit_offset_cents):02d}_to{int(args.entry_timeout_bars)}_"
        f"fill{int(round(float(args.fill_through_cents)))}c"
    )


def selection_name(score_floor: float) -> str:
    floor_text = f"{score_floor:.3f}".rstrip("0").rstrip(".")
    return f"online_limitlabel_floor{floor_text}"


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in str(raw).split(",") if item.strip()]


def round_cent(value: float) -> float:
    return round(round(float(value) * 100.0) / 100.0, 2)


def render_report(summary: dict[str, Any]) -> str:
    label = summary["label_summary"]
    audit = summary["no_future_audit"]
    lines = [
        "# TQQQ No-Quota Limit-Entry Source Signals",
        "",
        "## Decision",
        "",
        f"- decision: `{summary['decision']}`",
        f"- source bracket: `{summary['source_bracket']}`",
        f"- score floors: `{summary['score_floors']}`",
        "",
        "## Label Definition",
        "",
        f"- limit offset cents: `{summary['limit_offset_cents']}`",
        f"- entry timeout bars: `{summary['entry_timeout_bars']}`",
        f"- target/stop/hold: `${summary['target_per_share']:.2f}` / `${summary['stop_per_share']:.2f}` / `{summary['max_hold_minutes']}` minutes",
        f"- fill through cents: `{summary['fill_through_cents']}`",
        f"- label exit adverse per share: `${summary['label_exit_adverse_per_share']:.2f}`",
        f"- commission per share per side: `${summary['commission_per_share_side']:.2f}`",
        "",
        "## Label Stats",
        "",
        f"- source rows: `{label['rows']}`",
        f"- fill rate: `{label['fill_rate']:.2%}`",
        f"- win rate all rows: `{label['label_win_rate_all']:.2%}`",
        f"- win rate filled rows: `{label['label_win_rate_filled']:.2%}`",
        f"- avg stressed net/share all rows: `${label['avg_stressed_net_per_share_all']:.4f}`",
        f"- avg stressed net/share filled rows: `${label['avg_stressed_net_per_share_filled']:.4f}`",
        "",
        "## Walk-Forward Source",
        "",
        f"- sessions: `{summary['first_session']}` -> `{summary['last_session']}` ({summary['sessions']})",
        f"- model features: `{summary['model_features']}`",
        f"- AUC mean: `{summary['auc_mean']:.3f}` over `{summary['auc_blocks']}` blocks",
        f"- output rows: `{summary['selected_signal_rows']}`",
        "",
        "## Floor Summaries",
        "",
    ]
    for floor in summary["floor_summaries"]:
        lines.extend(
            [
                f"- `{floor['selection']}`: signals `{floor['selected_signals']}`, sessions `{floor['selected_sessions']}`, "
                f"max/day `{floor['max_signals_per_day']}`, raw win `{floor['raw_selected_label_win_rate']:.2%}`, "
                f"raw fill `{floor['raw_selected_fill_rate']:.2%}`",
            ]
        )
    lines.extend(
        [
            "",
            "## No-Future Audit",
            "",
            f"- limit price from signal close known after signal bar close: `{audit['limit_price_from_signal_close_known_after_signal_bar_close']}`",
            f"- fill search starts signal_index + 1: `{audit['fill_search_starts_signal_index_plus_one']}`",
            f"- walk-forward train before test: `{audit['walk_forward_train_before_test']}`",
            f"- score thresholds from train-fold quantiles only: `{audit['score_thresholds_from_train_fold_quantiles_only']}`",
            f"- no daily top-score: `{audit['no_daily_top_score']}`",
            f"- no daily quota: `{audit['no_daily_quota']}`",
            f"- premarket/extended features known before RTH decision: `{audit['premarket_and_extended_features_as_of_before_rth_decision']}`",
            "",
            "## Files",
            "",
            f"- signals: `{summary['signals_csv']}`",
            f"- summary: `{summary['summary_json']}`",
            "",
            "## Next",
            "",
            "- Build a chronological-gap action universe from this source stream.",
            "- Run the same action-policy scanner with no daily quota and one submitted limit order per signal.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
