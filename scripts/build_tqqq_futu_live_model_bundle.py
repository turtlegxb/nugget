#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_tqqq_futu_sub_paper_trade import (  # noqa: E402
    DEFAULT_LIVE_BRACKET,
    DEFAULT_LIVE_DEPLOYMENT_ARTIFACT,
    DEFAULT_LIVE_HISTORY_DATA,
    DEFAULT_LIVE_LABEL_ADVERSE_PER_SHARE,
    DEFAULT_LIVE_MODEL_BUNDLE,
    DEFAULT_LIVE_ORDER_UNIVERSE,
    DEFAULT_PAPER_POLICY,
    DEFAULT_STRATEGY_LABEL,
    LiveSignalEngine,
    current_ny_date,
    runtime_paths,
)


DEFAULT_BUILD_LOG_DIR = ROOT_DIR / "data/tmp/tqqq_futu_live_model_bundle_build"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the persisted live model bundle for TQQQ Futu daily runs.")
    parser.add_argument("--session-date", default=current_ny_date())
    parser.add_argument("--out", type=Path, default=DEFAULT_LIVE_MODEL_BUNDLE)
    parser.add_argument("--build-log-dir", type=Path, default=DEFAULT_BUILD_LOG_DIR)
    parser.add_argument("--strategy-label", default=DEFAULT_STRATEGY_LABEL)
    parser.add_argument("--paper-policy", default=DEFAULT_PAPER_POLICY)
    parser.add_argument("--live-order-universe", type=Path, default=DEFAULT_LIVE_ORDER_UNIVERSE)
    parser.add_argument("--live-history-data", type=Path, default=DEFAULT_LIVE_HISTORY_DATA)
    parser.add_argument("--live-deployment-artifact", type=Path, default=DEFAULT_LIVE_DEPLOYMENT_ARTIFACT)
    parser.add_argument("--live-bracket", default=DEFAULT_LIVE_BRACKET)
    parser.add_argument("--live-fill-through-cents", type=float, default=1.0)
    parser.add_argument("--live-label-adverse-per-share", type=float, default=DEFAULT_LIVE_LABEL_ADVERSE_PER_SHARE)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    args = parser.parse_args()

    build_dir = args.build_log_dir / str(args.session_date)
    paths = runtime_paths(build_dir, str(args.session_date))
    engine_args = argparse.Namespace(
        session_date=str(args.session_date),
        strategy_label=str(args.strategy_label),
        paper_policy=str(args.paper_policy),
        trade_code="US.TQQQ",
        live_order_universe=args.live_order_universe,
        live_history_data=args.live_history_data,
        live_deployment_artifact=args.live_deployment_artifact,
        live_model_bundle=args.out,
        require_live_model_bundle=False,
        rebuild_live_model_bundle=True,
        live_bracket=str(args.live_bracket),
        live_fill_through_cents=float(args.live_fill_through_cents),
        live_label_adverse_per_share=float(args.live_label_adverse_per_share),
        live_min_rth_bars=35,
        commission_per_share_side=float(args.commission_per_share_side),
    )

    engine = LiveSignalEngine(engine_args, paths)
    summary = summarize_bundle(args, engine)
    summary_path = args.out.with_suffix(".summary.json")
    report_path = args.out.with_suffix(".report.md")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(render_report(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def summarize_bundle(args: argparse.Namespace, engine: LiveSignalEngine) -> dict[str, Any]:
    try:
        import joblib
    except ImportError:
        joblib = None
    training = engine.training
    metadata = dict(training.get("_bundle_metadata", {}))
    if joblib is not None and Path(args.out).exists():
        bundle = joblib.load(args.out)
        if isinstance(bundle, dict):
            metadata = {key: value for key, value in bundle.items() if key != "training"}
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "model_bundle": str(args.out),
        "summary_json": str(args.out.with_suffix(".summary.json")),
        "report_md": str(args.out.with_suffix(".report.md")),
        "session_date": str(args.session_date),
        "artifact_fold": engine.artifact_fold.get("fold", "") if engine.artifact_fold else "",
        "threshold_source": str(training.get("threshold_source", "")),
        "training_rows": int(training.get("training_rows", 0)),
        "filled_training_rows": int(training.get("filled_training_rows", 0)),
        "feature_count": int(len(training.get("feature_columns", []))),
        "first_session": str(training.get("first_session", "")),
        "last_session": str(training.get("last_session", "")),
        "soft_fill_threshold": float(training.get("soft_fill_threshold", 0.0)),
        "thresholds": training.get("thresholds", {}),
        "deployment_artifact": str(args.live_deployment_artifact),
        "deployment_artifact_sha256": metadata.get("deployment_artifact_sha256", ""),
        "live_order_universe": str(args.live_order_universe),
        "live_history_data": str(args.live_history_data),
    }


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# TQQQ Futu Live Model Bundle",
        "",
        f"- generated_at_utc: `{summary['generated_at_utc']}`",
        f"- model_bundle: `{summary['model_bundle']}`",
        f"- session_date: `{summary['session_date']}`",
        f"- artifact_fold: `{summary['artifact_fold']}`",
        f"- threshold_source: `{summary['threshold_source']}`",
        f"- training_rows: `{summary['training_rows']}`",
        f"- filled_training_rows: `{summary['filled_training_rows']}`",
        f"- feature_count: `{summary['feature_count']}`",
        f"- first_session / last_session: `{summary['first_session']} / {summary['last_session']}`",
        f"- soft_fill_threshold: `{summary['soft_fill_threshold']}`",
        "",
        "## Thresholds",
        "",
    ]
    for key, value in summary.get("thresholds", {}).items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
