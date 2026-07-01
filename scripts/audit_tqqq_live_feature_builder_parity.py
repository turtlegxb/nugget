#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_tqqq_futu_sub_paper_trade as live  # noqa: E402


DEFAULT_OUT_DIR = live.DEFAULT_STRATEGY_DIR / "live_feature_builder_parity_audit"
DEFAULT_LIVE_ORDER_UNIVERSE = live.DEFAULT_LIVE_ORDER_UNIVERSE
DEFAULT_LIVE_DEPLOYMENT_ARTIFACT = live.DEFAULT_LIVE_DEPLOYMENT_ARTIFACT
KEY_COLUMNS = ["signal_index", "base_key", "variant", "limit_price", "entry_timeout_bars"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the TQQQ live feature builder without using same-day reference rows. "
            "The script generates candidates from replayed bars, enriches them with the live feature builder, "
            "and compares them with the research order-universe rows for the same session/signals."
        )
    )
    parser.add_argument("--session-date", required=True)
    parser.add_argument("--bars-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--live-order-universe", type=Path, default=DEFAULT_LIVE_ORDER_UNIVERSE)
    parser.add_argument("--live-deployment-artifact", type=Path, default=DEFAULT_LIVE_DEPLOYMENT_ARTIFACT)
    parser.add_argument("--live-bracket", default=live.DEFAULT_LIVE_BRACKET)
    parser.add_argument("--trade-code", default="US.TQQQ")
    parser.add_argument("--codes", default=live.DEFAULT_CODES)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--max-signals", type=int, default=0, help="0 means audit every reference signal.")
    parser.add_argument("--max-report-features", type=int, default=30)
    return parser.parse_args()


def build_live_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        candidate_orders=ROOT_DIR / "data/tmp/nonexistent_live_feature_audit_candidates.csv",
        out_dir=args.out_dir,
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
        live_history_data=live.DEFAULT_LIVE_HISTORY_DATA,
        live_deployment_artifact=args.live_deployment_artifact,
        live_model_bundle=live.DEFAULT_LIVE_MODEL_BUNDLE,
        require_live_model_bundle=False,
        rebuild_live_model_bundle=False,
        live_bracket=str(args.live_bracket),
        live_fill_through_cents=1.0,
        live_label_adverse_per_share=live.DEFAULT_LIVE_LABEL_ADVERSE_PER_SHARE,
        live_min_rth_bars=35,
        live_generate_on_bootstrap=False,
        execution_policy="best-score-per-signal",
        entry_fill_through_cents=1.0,
        initial_capital=20000.0,
        daily_loss_limit=500.0,
        commission_per_share_side=0.03,
        include_future_signals=False,
        allow_short=False,
        max_orders=0,
    )


def build_feature_only_engine(args: argparse.Namespace) -> live.LiveSignalEngine:
    live_args = build_live_args(args)
    paths = live.runtime_paths(args.out_dir / "_audit_runtime", str(args.session_date))
    return live.LiveSignalEngine(live_args, paths, load_models=False)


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
        engine.observe_bar(live.normalize_kline_row(row, source="feature_audit_replay"))
        count += 1
    return count


def build_live_feature_rows(engine: live.LiveSignalEngine, session: live.RthSessionView, signals: list[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for signal_index in signals:
        rows: list[dict[str, Any]] = []
        live.add_snapback_orders(rows, set(), session.session_date, session, int(signal_index))
        if not rows:
            continue
        candidates = pd.DataFrame(rows)
        candidates = candidates[
            (candidates["motif"].astype(str) == "snapback_limit")
            & (candidates["side"].astype(str) == "long")
        ].copy()
        candidates = engine.filter_allowed_live_universe(candidates)
        if candidates.empty:
            continue
        frames.append(engine.enrich_live_candidates(candidates, session, int(signal_index)))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False).reset_index(drop=True)


def normalize_key_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "signal_index" in out.columns:
        out["signal_index"] = pd.to_numeric(out["signal_index"], errors="coerce").astype("Int64")
    if "entry_timeout_bars" in out.columns:
        out["entry_timeout_bars"] = pd.to_numeric(out["entry_timeout_bars"], errors="coerce").astype("Int64")
    if "limit_price" in out.columns:
        out["limit_price"] = pd.to_numeric(out["limit_price"], errors="coerce").round(6)
    for column in ("base_key", "variant"):
        if column in out.columns:
            out[column] = out[column].astype(str)
    return out


def compare_feature_frames(
    live_frame: pd.DataFrame,
    reference_frame: pd.DataFrame,
    feature_columns: list[str],
    *,
    tolerance: float,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    live_norm = normalize_key_columns(live_frame)
    ref_norm = normalize_key_columns(reference_frame)
    key_columns = [column for column in KEY_COLUMNS if column in live_norm.columns and column in ref_norm.columns]
    merged = live_norm.merge(ref_norm, on=key_columns, how="outer", suffixes=("_live", "_ref"), indicator=True)
    key_diff = merged[merged["_merge"] != "both"][key_columns + ["_merge"]].copy()
    both = merged[merged["_merge"] == "both"].copy()

    feature_rows: list[dict[str, Any]] = []
    for feature in feature_columns:
        live_col = feature if feature in key_columns else f"{feature}_live"
        ref_col = feature if feature in key_columns else f"{feature}_ref"
        live_exists = live_col in both.columns
        ref_exists = ref_col in both.columns
        row: dict[str, Any] = {
            "feature": feature,
            "compared_rows": int(len(both)),
            "live_column_exists": bool(live_exists),
            "reference_column_exists": bool(ref_exists),
            "nan_mismatch_rows": 0,
            "max_abs_diff": math.nan,
            "mean_abs_diff": math.nan,
            "passed": False,
        }
        if not live_exists or not ref_exists:
            feature_rows.append(row)
            continue
        live_values = pd.to_numeric(both[live_col], errors="coerce")
        ref_values = pd.to_numeric(both[ref_col], errors="coerce")
        nan_mismatch = int((live_values.isna() != ref_values.isna()).sum())
        diff = (live_values - ref_values).abs()
        finite_diff = diff.replace([np.inf, -np.inf], np.nan).dropna()
        max_abs = float(finite_diff.max()) if not finite_diff.empty else 0.0
        mean_abs = float(finite_diff.mean()) if not finite_diff.empty else 0.0
        row.update(
            {
                "nan_mismatch_rows": nan_mismatch,
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
                "passed": bool(nan_mismatch == 0 and max_abs <= float(tolerance)),
            }
        )
        feature_rows.append(row)

    feature_frame = pd.DataFrame(feature_rows)
    failed_features = int((~feature_frame["passed"].astype(bool)).sum()) if not feature_frame.empty else 0
    summary = {
        "live_rows": int(len(live_norm)),
        "reference_rows": int(len(ref_norm)),
        "matched_rows": int(len(both)),
        "key_diff_rows": int(len(key_diff)),
        "feature_count": int(len(feature_columns)),
        "failed_features": failed_features,
        "max_abs_diff": float(feature_frame["max_abs_diff"].replace([np.inf, -np.inf], np.nan).max())
        if not feature_frame.empty
        else math.nan,
        "passed": bool(len(key_diff) == 0 and failed_features == 0),
    }
    return summary, feature_frame, key_diff


def build_audit(args: argparse.Namespace) -> dict[str, Any]:
    engine = build_feature_only_engine(args)
    replay_bar_rows = feed_replay_bars(engine, args.bars_csv)
    session = engine.current_rth_session()
    feature_columns = list(engine.artifact.get("feature_columns", []))
    reference = engine.reference_session_rows.copy()
    if session is None:
        raise SystemExit("no RTH TQQQ session could be built from replay bars")
    if reference.empty:
        raise SystemExit(f"no same-day reference rows found for {args.session_date}")
    signals = sorted(reference["signal_index"].dropna().astype(int).unique().tolist())
    if int(args.max_signals) > 0:
        signals = signals[: int(args.max_signals)]
        reference = reference[reference["signal_index"].astype("Int64").isin(signals)].copy()
    live_features = build_live_feature_rows(engine, session, signals)
    comparison, feature_rows, key_diff = compare_feature_frames(
        live_features,
        reference,
        feature_columns,
        tolerance=float(args.tolerance),
    )
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": str(args.session_date),
        "decision": "PASS" if comparison["passed"] else "FAIL",
        "passed": bool(comparison["passed"]),
        "inputs": {
            "bars_csv": str(args.bars_csv),
            "live_order_universe": str(args.live_order_universe),
            "live_deployment_artifact": str(args.live_deployment_artifact),
            "live_bracket": str(args.live_bracket),
            "tolerance": float(args.tolerance),
            "max_signals": int(args.max_signals),
        },
        "summary": {
            **comparison,
            "replay_bar_rows": int(replay_bar_rows),
            "rth_bars": int(len(session)),
            "audited_signals": int(len(signals)),
            "reference_session_rows": int(len(engine.reference_session_rows)),
        },
        "top_failed_features": top_failed_features(feature_rows, int(args.max_report_features)),
        "diagnosis": failure_diagnosis(comparison, feature_rows),
        "_feature_rows": feature_rows,
        "_key_diff_rows": key_diff,
        "_live_feature_rows": live_features,
    }


def top_failed_features(feature_rows: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    if feature_rows.empty:
        return []
    failed = feature_rows[~feature_rows["passed"].astype(bool)].copy()
    if failed.empty:
        return []
    failed["_rank_diff"] = pd.to_numeric(failed["max_abs_diff"], errors="coerce").fillna(math.inf)
    failed = failed.sort_values(["_rank_diff", "nan_mismatch_rows", "feature"], ascending=[False, False, True])
    rows = failed.drop(columns=["_rank_diff"]).head(max(0, int(limit))).to_dict("records")
    return [json_safe(row) for row in rows]


def failure_diagnosis(comparison: dict[str, Any], feature_rows: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    failed = feature_rows[~feature_rows["passed"].astype(bool)].copy() if not feature_rows.empty else pd.DataFrame()
    if int(comparison.get("key_diff_rows", 0)) == 0:
        rows.append(
            {
                "code": "candidate_universe_aligned",
                "severity": "info",
                "detail": "Generated live candidate keys match the research universe; drift is in feature values, not candidate construction.",
            }
        )
    else:
        rows.append(
            {
                "code": "candidate_key_mismatch",
                "severity": "blocker",
                "detail": f"{comparison.get('key_diff_rows')} generated/reference candidate keys did not match.",
            }
        )
    failed_features = set(failed["feature"].astype(str).tolist()) if not failed.empty else set()
    if {"qqq_close_pos", "uvxy_close_pos"} & failed_features:
        rows.append(
            {
                "code": "cross_symbol_close_pos_high_low_mismatch",
                "severity": "blocker",
                "detail": "Cross-symbol session_move/prev5/ret_std can match while close_pos differs, pointing to high/low source or cumulative range differences.",
            }
        )
    if any("_path_pre60_" in feature for feature in failed_features):
        rows.append(
            {
                "code": "pre60_source_mismatch",
                "severity": "blocker",
                "detail": "Same-session pre60 path features differ between Futu replay bars and the research feature source.",
            }
        )
    if any(feature.startswith("norm_") for feature in failed_features):
        rows.append(
            {
                "code": "normalized_feature_denominator_drift",
                "severity": "blocker",
                "detail": "Normalized feature differences are amplified by pre60 realized-vol denominator drift.",
            }
        )
    if not failed_features:
        rows.append({"code": "all_features_within_tolerance", "severity": "info", "detail": "No feature drift detected."})
    return rows


def json_safe(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        if pd.isna(value):
            out[key] = None
        elif isinstance(value, (np.integer, np.floating)):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def write_outputs(args: argparse.Namespace, audit: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"live_feature_builder_parity_{args.session_date}"
    feature_rows = audit.pop("_feature_rows")
    key_diff_rows = audit.pop("_key_diff_rows")
    live_feature_rows = audit.pop("_live_feature_rows")
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    features_path = out_dir / f"{stem}_features.csv"
    key_diff_path = out_dir / f"{stem}_key_diffs.csv"
    live_rows_path = out_dir / f"{stem}_live_rows.csv"
    feature_rows.to_csv(features_path, index=False)
    key_diff_rows.to_csv(key_diff_path, index=False)
    live_feature_rows.to_csv(live_rows_path, index=False)
    audit["artifacts"] = {
        "feature_rows": str(features_path),
        "key_diff_rows": str(key_diff_path),
        "live_feature_rows": str(live_rows_path),
    }
    json_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(audit), encoding="utf-8")
    return json_path, md_path


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# TQQQ Live Feature Builder Parity Audit",
        "",
        f"- generated_at_utc: `{audit['generated_at_utc']}`",
        f"- session_date: `{audit['session_date']}`",
        f"- decision: `{audit['decision']}`",
        f"- passed: `{audit['passed']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in audit["summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Inputs", ""])
    for key, value in audit["inputs"].items():
        lines.append(f"- {key}: `{value}`")
    if audit["top_failed_features"]:
        lines.extend(["", "## Top Failed Features", ""])
        lines.append("| feature | max_abs_diff | mean_abs_diff | nan_mismatch_rows |")
        lines.append("|---|---:|---:|---:|")
        for row in audit["top_failed_features"]:
            lines.append(
                f"| `{row['feature']}` | {row.get('max_abs_diff')} | "
                f"{row.get('mean_abs_diff')} | {row.get('nan_mismatch_rows')} |"
            )
    if audit.get("diagnosis"):
        lines.extend(["", "## Diagnosis", ""])
        for row in audit["diagnosis"]:
            lines.append(f"- `{row['code']}` ({row['severity']}): {row['detail']}")
    lines.extend(["", "## Artifacts", ""])
    for key, value in audit["artifacts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- PASS means the no-reference live builder reproduced the research-side candidate keys and all deployment artifact feature columns within tolerance.",
            "- FAIL means future real-time days can still diverge from the current research feature surface unless the feature source/formulas are reconciled or the model is retrained for the live data source.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    audit = build_audit(args)
    json_path, md_path = write_outputs(args, audit)
    print(json.dumps({"audit": str(json_path), "report": str(md_path), "decision": audit["decision"]}, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
