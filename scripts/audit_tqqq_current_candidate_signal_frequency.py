#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_tqqq_futu_sub_paper_trade as live  # noqa: E402


DEFAULT_OUT_DIR = live.DEFAULT_STRATEGY_DIR / "signal_frequency_audit"
ALLOWED_LOOKBACKS = (5, 10)
ALLOWED_MOVE_BPS = (15, 25)
ALLOWED_WICK_MIN = 0.03


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit why the current TQQQ frozen candidate did or did not emit live signals. "
            "The audit reuses the live runner's snapback raw candidate generation, allowed-universe filter, "
            "feature builder, model bundle, and profile gate, then writes raw/allowed/gated frequency evidence."
        )
    )
    parser.add_argument("--session-date", required=True)
    parser.add_argument("--bars-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--live-order-universe", type=Path, default=live.DEFAULT_LIVE_ORDER_UNIVERSE)
    parser.add_argument("--live-deployment-artifact", type=Path, default=live.DEFAULT_LIVE_DEPLOYMENT_ARTIFACT)
    parser.add_argument("--live-model-bundle", type=Path, default=live.DEFAULT_LIVE_MODEL_BUNDLE)
    parser.add_argument("--live-feature-parity-report", type=Path, default=live.DEFAULT_LIVE_FEATURE_PARITY_REPORT)
    parser.add_argument("--live-history-data", type=Path, default=live.DEFAULT_LIVE_HISTORY_DATA)
    parser.add_argument("--live-bracket", default=live.DEFAULT_LIVE_BRACKET)
    parser.add_argument("--trade-code", default="US.TQQQ")
    parser.add_argument("--codes", default=live.DEFAULT_CODES)
    parser.add_argument("--execution-policy", default="best-score-per-signal")
    parser.add_argument("--live-min-rth-bars", type=int, default=35)
    parser.add_argument("--top-near-misses", type=int, default=40)
    return parser.parse_args()


def build_live_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        candidate_orders=ROOT_DIR / "data/tmp/empty_tqqq_candidate_orders.csv",
        out_dir=args.out_dir / "_runtime",
        session_date=str(args.session_date),
        strategy_label=live.DEFAULT_STRATEGY_LABEL,
        paper_policy=live.DEFAULT_PAPER_POLICY,
        codes=str(args.codes),
        trade_code=str(args.trade_code),
        host="127.0.0.1",
        port=11111,
        duration_seconds=0,
        quote_session="ALL",
        bootstrap_bars=120,
        replay_bars_csv=args.bars_csv,
        enable_live_signals=True,
        live_order_universe=args.live_order_universe,
        live_history_data=args.live_history_data,
        live_deployment_artifact=args.live_deployment_artifact,
        live_model_bundle=args.live_model_bundle,
        live_feature_parity_report=args.live_feature_parity_report,
        require_live_feature_parity_pass=True,
        allow_unvalidated_live_feature_builder=False,
        require_live_model_bundle=True,
        rebuild_live_model_bundle=False,
        live_bracket=str(args.live_bracket),
        live_fill_through_cents=1.0,
        live_label_adverse_per_share=live.DEFAULT_LIVE_LABEL_ADVERSE_PER_SHARE,
        live_min_rth_bars=int(args.live_min_rth_bars),
        live_generate_on_bootstrap=False,
        execution_policy=str(args.execution_policy),
        entry_fill_through_cents=1.0,
        initial_capital=20000.0,
        daily_loss_limit=500.0,
        commission_per_share_side=0.03,
        include_future_signals=False,
        allow_short=False,
        max_orders=0,
    )


def feed_replay_bars(engine: live.LiveSignalEngine, bars_csv: Path) -> int:
    if not bars_csv.exists():
        raise SystemExit(f"bars csv not found: {bars_csv}")
    bars = pd.read_csv(bars_csv)
    if bars.empty:
        raise SystemExit(f"bars csv is empty: {bars_csv}")
    sort_col = "bar_time_utc" if "bar_time_utc" in bars.columns else "time_key"
    bars["_bar_time_utc_sort"] = pd.to_datetime(bars[sort_col], utc=True, errors="coerce")
    bars = bars.sort_values(["_bar_time_utc_sort", "code"]).drop(columns=["_bar_time_utc_sort"])
    count = 0
    for row in bars.to_dict("records"):
        engine.observe_bar(live.normalize_kline_row(row, source="signal_frequency_audit"))
        count += 1
    return count


def finite(value: Any, default: float = math.nan) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def long_condition_snapshot(session: live.RthSessionView, index: int, lookback: int) -> dict[str, Any]:
    open_price = finite(session.open[index])
    high_price = finite(session.high[index])
    low_price = finite(session.low[index])
    close_price = finite(session.close[index])
    prev_close = finite(session.close[index - lookback]) if index >= lookback else math.nan
    lower_wick = max(0.0, min(open_price, close_price) - low_price) if all(
        math.isfinite(v) for v in (open_price, close_price, low_price)
    ) else math.nan
    move = (close_price - prev_close) / max(prev_close, 1e-9) if math.isfinite(prev_close) else math.nan
    drop_bps = -move * 10000.0 if math.isfinite(move) else math.nan
    body_ok = bool(math.isfinite(close_price) and math.isfinite(open_price) and close_price >= open_price)
    return {
        "lookback": int(lookback),
        "open": open_price,
        "high": high_price,
        "low": low_price,
        "close": close_price,
        "prev_close": prev_close,
        "move": move,
        "drop_bps": drop_bps,
        "lower_wick": lower_wick,
        "body_ok": body_ok,
    }


def allowed_condition_hits(snapshot: dict[str, Any]) -> dict[str, bool]:
    drop_bps = finite(snapshot.get("drop_bps"))
    lower_wick = finite(snapshot.get("lower_wick"))
    body_ok = bool(snapshot.get("body_ok"))
    return {
        f"lb{snapshot['lookback']}_move{move_bps}bp_wick03c": bool(
            body_ok and drop_bps >= float(move_bps) and lower_wick >= ALLOWED_WICK_MIN
        )
        for move_bps in ALLOWED_MOVE_BPS
    }


def nearest_allowed_reason(snapshot: dict[str, Any]) -> str:
    missing: list[str] = []
    if not bool(snapshot.get("body_ok")):
        missing.append("body_not_green_or_flat")
    if finite(snapshot.get("drop_bps"), default=-math.inf) < min(ALLOWED_MOVE_BPS):
        missing.append("drop_lt_15bp")
    if finite(snapshot.get("lower_wick"), default=-math.inf) < ALLOWED_WICK_MIN:
        missing.append("lower_wick_lt_3c")
    return "+".join(missing) if missing else "allowed_raw_condition_met"


def best_allowed_near_miss(session: live.RthSessionView, index: int) -> dict[str, Any]:
    rows = [long_condition_snapshot(session, index, lookback) for lookback in ALLOWED_LOOKBACKS if index >= lookback]
    if not rows:
        return {}
    for row in rows:
        hits = allowed_condition_hits(row)
        row["allowed_condition_met"] = any(hits.values())
        row["allowed_condition_hits"] = ",".join(key for key, value in hits.items() if value)
        row["nearest_reason"] = nearest_allowed_reason(row)
        row["drop_shortfall_bps"] = max(0.0, min(ALLOWED_MOVE_BPS) - finite(row.get("drop_bps"), default=-math.inf))
        row["wick_shortfall"] = max(0.0, ALLOWED_WICK_MIN - finite(row.get("lower_wick"), default=-math.inf))
        row["near_score"] = (
            max(finite(row.get("drop_bps"), default=-999.0), -999.0)
            + 100.0 * min(finite(row.get("lower_wick"), default=0.0), 0.10)
            + (10.0 if row.get("body_ok") else 0.0)
        )
    return max(rows, key=lambda row: finite(row.get("near_score"), default=-math.inf))


def scan_session(engine: live.LiveSignalEngine, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    session = engine.current_rth_session()
    if session is None:
        raise SystemExit(f"no RTH session found for {args.session_date} in {args.bars_csv}")

    scan_rows: list[dict[str, Any]] = []
    near_rows: list[dict[str, Any]] = []
    allowed_frames: list[pd.DataFrame] = []
    gated_frames: list[pd.DataFrame] = []
    start_index = max(0, int(args.live_min_rth_bars) - 1)
    for signal_index in range(start_index, len(session)):
        source_time = live.parse_iso_utc(str(session.timestamp[signal_index]))
        raw_rows: list[dict[str, Any]] = []
        live.add_snapback_orders(raw_rows, set(), session.session_date, session, signal_index)
        raw = pd.DataFrame(raw_rows)
        raw_long = raw[
            (raw.get("motif", pd.Series(dtype=str)).astype(str) == "snapback_limit")
            & (raw.get("side", pd.Series(dtype=str)).astype(str) == "long")
        ].copy() if not raw.empty else pd.DataFrame()
        allowed = engine.filter_allowed_live_universe(raw_long) if not raw_long.empty else pd.DataFrame()
        gated = pd.DataFrame()
        if not allowed.empty:
            enriched = engine.enrich_live_candidates(allowed, session, signal_index)
            scored = engine.score_and_gate(enriched)
            allowed_frames.append(enriched)
            if not scored.empty:
                gated = scored
                gated_frames.append(gated)

        near = best_allowed_near_miss(session, signal_index)
        near_row = {
            "session_date": session.session_date,
            "signal_index": int(signal_index),
            "source_signal_time_utc": source_time.isoformat(),
            "minute": int(session.minute[signal_index]),
            **near,
        }
        near_rows.append(near_row)
        scan_rows.append(
            {
                "session_date": session.session_date,
                "signal_index": int(signal_index),
                "source_signal_time_utc": source_time.isoformat(),
                "minute": int(session.minute[signal_index]),
                "raw_snapback_long_rows": int(len(raw_long)),
                "allowed_candidate_rows": int(len(allowed)),
                "gated_candidate_rows": int(len(gated)),
                "allowed_condition_met": bool(near.get("allowed_condition_met", False)),
                "nearest_reason": str(near.get("nearest_reason", "")),
                "best_allowed_drop_bps": finite(near.get("drop_bps")),
                "best_allowed_lower_wick": finite(near.get("lower_wick")),
                "best_allowed_body_ok": bool(near.get("body_ok", False)),
                "allowed_condition_hits": str(near.get("allowed_condition_hits", "")),
            }
        )

    allowed_all = pd.concat(allowed_frames, ignore_index=True, sort=False) if allowed_frames else pd.DataFrame()
    gated_all = pd.concat(gated_frames, ignore_index=True, sort=False) if gated_frames else pd.DataFrame()
    return pd.DataFrame(scan_rows), pd.DataFrame(near_rows), allowed_all, gated_all


def summarize(
    *,
    args: argparse.Namespace,
    replay_bar_rows: int,
    engine: live.LiveSignalEngine,
    scan_rows: pd.DataFrame,
    near_rows: pd.DataFrame,
    allowed: pd.DataFrame,
    gated: pd.DataFrame,
) -> dict[str, Any]:
    raw_signal_rows = int((scan_rows["raw_snapback_long_rows"] > 0).sum()) if not scan_rows.empty else 0
    allowed_signal_rows = int((scan_rows["allowed_candidate_rows"] > 0).sum()) if not scan_rows.empty else 0
    gated_signal_rows = int((scan_rows["gated_candidate_rows"] > 0).sum()) if not scan_rows.empty else 0
    reason_counts = (
        scan_rows["nearest_reason"].value_counts(dropna=False).to_dict() if "nearest_reason" in scan_rows else {}
    )
    condition_hit_counts: dict[str, int] = {}
    if "allowed_condition_hits" in scan_rows:
        for value in scan_rows["allowed_condition_hits"].dropna().astype(str):
            for key in value.split(","):
                if key:
                    condition_hit_counts[key] = condition_hit_counts.get(key, 0) + 1

    best_drop = float(near_rows["drop_bps"].max()) if "drop_bps" in near_rows and near_rows["drop_bps"].notna().any() else math.nan
    best_wick = float(near_rows["lower_wick"].max()) if "lower_wick" in near_rows and near_rows["lower_wick"].notna().any() else math.nan
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "session_date": str(args.session_date),
        "bars_csv": str(args.bars_csv),
        "replay_bar_rows": int(replay_bar_rows),
        "strategy_label": live.DEFAULT_STRATEGY_LABEL,
        "deployment_artifact": str(args.live_deployment_artifact),
        "model_bundle": str(args.live_model_bundle),
        "threshold_source": str(engine.training.get("threshold_source", "")),
        "thresholds": engine.training.get("thresholds", {}),
        "artifact_fold": engine.artifact_fold.get("fold", "") if engine.artifact_fold else "",
        "live_feature_parity_gate": engine.live_feature_parity_gate,
        "scanned_signal_rows": int(len(scan_rows)),
        "raw_snapback_long_rows": int(scan_rows["raw_snapback_long_rows"].sum()) if not scan_rows.empty else 0,
        "raw_snapback_long_signal_rows": raw_signal_rows,
        "allowed_candidate_rows": int(scan_rows["allowed_candidate_rows"].sum()) if not scan_rows.empty else 0,
        "allowed_candidate_signal_rows": allowed_signal_rows,
        "gated_candidate_rows": int(scan_rows["gated_candidate_rows"].sum()) if not scan_rows.empty else 0,
        "gated_candidate_signal_rows": gated_signal_rows,
        "selected_execution_policy": str(args.execution_policy),
        "selected_execution_signal_rows": int(
            len(live.collapse_execution_policy(gated, str(args.execution_policy))) if not gated.empty else 0
        ),
        "nearest_reason_counts": {str(k): int(v) for k, v in reason_counts.items()},
        "allowed_condition_hit_counts": condition_hit_counts,
        "best_drop_bps": best_drop,
        "best_lower_wick": best_wick,
        "conclusion": classify_conclusion(scan_rows),
    }


def classify_conclusion(scan_rows: pd.DataFrame) -> str:
    if scan_rows.empty:
        return "no_scannable_rth_rows"
    if int(scan_rows["raw_snapback_long_rows"].sum()) == 0:
        return "no_raw_snapback_long_candidates"
    if int(scan_rows["allowed_candidate_rows"].sum()) == 0:
        return "raw_candidates_filtered_by_allowed_universe"
    if int(scan_rows["gated_candidate_rows"].sum()) == 0:
        return "allowed_candidates_filtered_by_model_profile_gate"
    return "gated_candidates_available"


def write_report(path: Path, summary: dict[str, Any], top_near: pd.DataFrame) -> None:
    thresholds = summary.get("thresholds", {})
    reason_counts = summary.get("nearest_reason_counts", {})
    condition_counts = summary.get("allowed_condition_hit_counts", {})
    lines = [
        f"# TQQQ Current Candidate Signal-Frequency Audit - {summary['session_date']}",
        "",
        "## Summary",
        "",
        f"- conclusion: `{summary['conclusion']}`",
        f"- scanned signal rows: `{summary['scanned_signal_rows']}`",
        f"- raw snapback long rows/signals: `{summary['raw_snapback_long_rows']}` / `{summary['raw_snapback_long_signal_rows']}`",
        f"- allowed candidate rows/signals: `{summary['allowed_candidate_rows']}` / `{summary['allowed_candidate_signal_rows']}`",
        f"- gated candidate rows/signals: `{summary['gated_candidate_rows']}` / `{summary['gated_candidate_signal_rows']}`",
        f"- selected execution signal rows: `{summary['selected_execution_signal_rows']}`",
        f"- threshold source: `{summary['threshold_source']}`",
        f"- thresholds: score `{thresholds.get('score', '')}`, win `{thresholds.get('win', '')}`, ev `{thresholds.get('ev', '')}`, mfe `{thresholds.get('mfe', '')}`, mae `{thresholds.get('mae', '')}`",
        "",
        "## Diagnosis",
        "",
        diagnosis_text(summary),
        "",
        "## Nearest Condition Reasons",
        "",
    ]
    if reason_counts:
        lines.extend(f"- `{key}`: `{value}`" for key, value in reason_counts.items())
    else:
        lines.append("- none")
    lines.extend(["", "## Allowed Raw Condition Hits", ""])
    if condition_counts:
        lines.extend(f"- `{key}`: `{value}` signal rows" for key, value in sorted(condition_counts.items()))
    else:
        lines.append("- none")
    lines.extend(["", "## Top Near Misses", ""])
    if top_near.empty:
        lines.append("- none")
    else:
        keep = [
            "signal_index",
            "source_signal_time_utc",
            "minute",
            "lookback",
            "drop_bps",
            "lower_wick",
            "body_ok",
            "nearest_reason",
        ]
        lines.extend(markdown_table(top_near[[col for col in keep if col in top_near.columns]]))
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- source bars: `{summary['bars_csv']}`",
            f"- deployment artifact: `{summary['deployment_artifact']}`",
            f"- model bundle: `{summary['model_bundle']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_table(frame: pd.DataFrame) -> list[str]:
    if frame.empty:
        return ["- none"]
    columns = list(frame.columns)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for record in frame.to_dict("records"):
        values = []
        for column in columns:
            value = record.get(column, "")
            if isinstance(value, float):
                values.append("" if math.isnan(value) else f"{value:.6g}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return rows


def diagnosis_text(summary: dict[str, Any]) -> str:
    conclusion = summary.get("conclusion")
    if conclusion == "no_raw_snapback_long_candidates":
        return (
            "The live engine never reached allowed-universe filtering or model thresholds. "
            "The session did not produce a raw long snapback motif under the current upstream trigger."
        )
    if conclusion == "raw_candidates_filtered_by_allowed_universe":
        return (
            "Raw long snapback motifs appeared, but none matched the frozen candidate's allowed base/minute universe. "
            "The next optimization lever is universe breadth, not the model score threshold."
        )
    if conclusion == "allowed_candidates_filtered_by_model_profile_gate":
        return (
            "Allowed candidates appeared, but the multi-objective model profile rejected them. "
            "The next optimization lever is threshold/profile tiering or feature contribution."
        )
    if conclusion == "gated_candidates_available":
        return "The candidate emitted gated signals under the replay audit."
    return "No scannable RTH rows were available for this audit."


def top_near_misses(near_rows: pd.DataFrame, limit: int) -> pd.DataFrame:
    if near_rows.empty:
        return near_rows
    out = near_rows.copy()
    out["drop_bps"] = pd.to_numeric(out.get("drop_bps"), errors="coerce")
    out["lower_wick"] = pd.to_numeric(out.get("lower_wick"), errors="coerce")
    out["near_score"] = pd.to_numeric(out.get("near_score"), errors="coerce")
    out = out.sort_values(["allowed_condition_met", "near_score"], ascending=[False, False])
    return out.head(max(0, int(limit))).reset_index(drop=True)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    live_args = build_live_args(args)
    paths = live.runtime_paths(args.out_dir / "_runtime", str(args.session_date))
    engine = live.LiveSignalEngine(live_args, paths)
    replay_bar_rows = feed_replay_bars(engine, args.bars_csv)
    scan_rows, near_rows, allowed, gated = scan_session(engine, args)
    summary = summarize(
        args=args,
        replay_bar_rows=replay_bar_rows,
        engine=engine,
        scan_rows=scan_rows,
        near_rows=near_rows,
        allowed=allowed,
        gated=gated,
    )

    stem = f"signal_frequency_audit_{args.session_date}"
    summary_path = args.out_dir / f"{stem}.json"
    report_path = args.out_dir / f"{stem}.md"
    scan_path = args.out_dir / f"signal_frequency_scan_rows_{args.session_date}.csv"
    near_path = args.out_dir / f"signal_frequency_near_misses_{args.session_date}.csv"
    allowed_path = args.out_dir / f"signal_frequency_allowed_candidates_{args.session_date}.csv"
    gated_path = args.out_dir / f"signal_frequency_gated_candidates_{args.session_date}.csv"

    scan_rows.to_csv(scan_path, index=False)
    top_near = top_near_misses(near_rows, int(args.top_near_misses))
    top_near.to_csv(near_path, index=False)
    allowed.to_csv(allowed_path, index=False)
    gated.to_csv(gated_path, index=False)
    summary.update(
        {
            "outputs": {
                "summary": str(summary_path),
                "report": str(report_path),
                "scan_rows": str(scan_path),
                "near_misses": str(near_path),
                "allowed_candidates": str(allowed_path),
                "gated_candidates": str(gated_path),
            }
        }
    )
    summary_path.write_text(json.dumps(live.to_jsonable(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, top_near)
    print(json.dumps(live.to_jsonable(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
