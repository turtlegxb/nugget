from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low001_hybrid_strategy_package_v1"
DEFAULT_LOW_SUMMARY_CSV = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_low_tier_scale_calibration_hybrid_v1"
    / "low_tier_scale_calibration_summary.csv"
)
DEFAULT_LOW_SUMMARY_JSON = DEFAULT_LOW_SUMMARY_CSV.with_suffix(".json")
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_low_tier_scale_calibration_hybrid_v1"
    / "low_scale_0p01_orders.csv"
)
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_low_tier_scale_calibration_hybrid_v1"
    / "low_scale_0p01_scale_full_limit_low_patient_1c_fill2c_exitadv3c_trades.csv"
)
DEFAULT_REVIEW_HTML = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_low_tier_scale_calibration_hybrid_v1"
    / "low_scale_0p01_scale_full_limit_low_patient_1c_recent_30d_trade_review.html"
)
DEFAULT_REVIEW_CSV = DEFAULT_REVIEW_HTML.with_suffix(".csv")
DEFAULT_DAILY_PNL_SVG = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_low_tier_scale_calibration_hybrid_v1"
    / "low_scale_0p01_scale_full_limit_low_patient_1c_recent_30d_daily_pnl.svg"
)
DEFAULT_DAILY_PNL_CSV = DEFAULT_DAILY_PNL_SVG.with_suffix(".csv")
DEFAULT_PAPER_LOGGER = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_low001_hybrid_paper_logger_v1"
    / "paper_logger_summary.json"
)
DEFAULT_PAPER_PROBE = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_low001_hybrid_paper_logger_v1"
    / "paper_order_probe.csv"
)
DEFAULT_LIVE_AUDIT = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_low001_hybrid_live_fill_audit_v1"
    / "live_fill_audit_summary.json"
)
DEFAULT_SESSION_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_extended_session_klines_patched_20260626_v1"
    / "extended_session_klines_summary.json"
)
DEFAULT_FEATURE_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_patched_20260626_v1"
    / "extended_path_feature_summary.json"
)
DEFAULT_EXTENDED_FINDINGS = (
    ROOT_DIR
    / "data/research/tqqq_extended_session_klines_patched_20260626_v1"
    / "extended_time_kline_findings.md"
)
DEFAULT_EXTENDED_REVIEW_HTML = (
    ROOT_DIR
    / "data/research/tqqq_extended_session_klines_patched_20260626_v1"
    / "recent_30d_extended_session_review.html"
)
DEFAULT_DECISION_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_low_tier_scale_calibration_hybrid_v1"
    / "low_tier_execution_monitoring_decision.md"
)
DEFAULT_LIMIT_DECISION = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_closepos_limit_placement_hybrid_v1"
    / "hybrid_limit_placement_promotion_decision.md"
)
DEFAULT_QUEUE_SENSITIVITY_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_low001_hybrid_queue_sensitivity_v1"
    / "queue_sensitivity_summary.json"
)
DEFAULT_QUEUE_SENSITIVITY_REPORT = DEFAULT_QUEUE_SENSITIVITY_SUMMARY.with_name("queue_sensitivity_report.md")
DEFAULT_LIMIT_POLICY_BREAKPOINT_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_low001_hybrid_limit_policy_queue_breakpoint_v1"
    / "limit_placement_summary.json"
)
DEFAULT_LIMIT_POLICY_BREAKPOINT_REPORT = DEFAULT_LIMIT_POLICY_BREAKPOINT_SUMMARY.with_name("limit_placement_report.md")
DEFAULT_LIMIT_POLICY_BREAKPOINT_DECISION = DEFAULT_LIMIT_POLICY_BREAKPOINT_SUMMARY.with_name(
    "limit_policy_queue_breakpoint_decision.md"
)
DEFAULT_FRAGILITY_AUDIT_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_low001_hybrid_fragility_audit_v1"
    / "fragility_audit_summary.json"
)
DEFAULT_FRAGILITY_AUDIT_REPORT = DEFAULT_FRAGILITY_AUDIT_SUMMARY.with_name("fragility_audit_report.md")
DEFAULT_ECONOMIC_SAMPLE_AUDIT_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_low001_hybrid_economic_sample_audit_v1"
    / "economic_sample_audit_summary.json"
)
DEFAULT_ECONOMIC_SAMPLE_AUDIT_REPORT = DEFAULT_ECONOMIC_SAMPLE_AUDIT_SUMMARY.with_name(
    "economic_sample_audit_report.md"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the current TQQQ UVXY-pre60 hybrid paper strategy package."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--low-summary-csv", type=Path, default=DEFAULT_LOW_SUMMARY_CSV)
    parser.add_argument("--low-summary-json", type=Path, default=DEFAULT_LOW_SUMMARY_JSON)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--review-html", type=Path, default=DEFAULT_REVIEW_HTML)
    parser.add_argument("--review-csv", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--daily-pnl-svg", type=Path, default=DEFAULT_DAILY_PNL_SVG)
    parser.add_argument("--daily-pnl-csv", type=Path, default=DEFAULT_DAILY_PNL_CSV)
    parser.add_argument("--paper-logger", type=Path, default=DEFAULT_PAPER_LOGGER)
    parser.add_argument("--paper-probe", type=Path, default=DEFAULT_PAPER_PROBE)
    parser.add_argument("--live-audit", type=Path, default=DEFAULT_LIVE_AUDIT)
    parser.add_argument("--session-summary", type=Path, default=DEFAULT_SESSION_SUMMARY)
    parser.add_argument("--feature-summary", type=Path, default=DEFAULT_FEATURE_SUMMARY)
    parser.add_argument("--extended-findings", type=Path, default=DEFAULT_EXTENDED_FINDINGS)
    parser.add_argument("--extended-review-html", type=Path, default=DEFAULT_EXTENDED_REVIEW_HTML)
    parser.add_argument("--decision-report", type=Path, default=DEFAULT_DECISION_REPORT)
    parser.add_argument("--limit-decision", type=Path, default=DEFAULT_LIMIT_DECISION)
    parser.add_argument("--queue-sensitivity-summary", type=Path, default=DEFAULT_QUEUE_SENSITIVITY_SUMMARY)
    parser.add_argument("--queue-sensitivity-report", type=Path, default=DEFAULT_QUEUE_SENSITIVITY_REPORT)
    parser.add_argument("--limit-policy-breakpoint-summary", type=Path, default=DEFAULT_LIMIT_POLICY_BREAKPOINT_SUMMARY)
    parser.add_argument("--limit-policy-breakpoint-report", type=Path, default=DEFAULT_LIMIT_POLICY_BREAKPOINT_REPORT)
    parser.add_argument("--limit-policy-breakpoint-decision", type=Path, default=DEFAULT_LIMIT_POLICY_BREAKPOINT_DECISION)
    parser.add_argument("--fragility-audit-summary", type=Path, default=DEFAULT_FRAGILITY_AUDIT_SUMMARY)
    parser.add_argument("--fragility-audit-report", type=Path, default=DEFAULT_FRAGILITY_AUDIT_REPORT)
    parser.add_argument("--economic-sample-audit-summary", type=Path, default=DEFAULT_ECONOMIC_SAMPLE_AUDIT_SUMMARY)
    parser.add_argument("--economic-sample-audit-report", type=Path, default=DEFAULT_ECONOMIC_SAMPLE_AUDIT_REPORT)
    parser.add_argument("--low-scale", type=float, default=0.01)
    parser.add_argument("--strategy-id", default="")
    parser.add_argument("--policy", default="scale_full_limit_low_patient_1c")
    parser.add_argument("--fill-through-cents", type=float, default=2.0)
    parser.add_argument("--exit-adverse-cents", type=float, default=3.0)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    low_summary = pd.read_csv(args.low_summary_csv)
    selected = select_summary_row(low_summary, args)
    orders = pd.read_csv(args.orders)
    trades = pd.read_csv(args.trades)
    low_summary_json = read_json(args.low_summary_json)
    paper_logger = read_json(args.paper_logger)
    live_audit = read_json(args.live_audit)
    sessions = read_json(args.session_summary)
    features = read_json(args.feature_summary)
    queue_sensitivity = read_json(args.queue_sensitivity_summary) if args.queue_sensitivity_summary.exists() else {}
    limit_policy_breakpoint = (
        read_json(args.limit_policy_breakpoint_summary) if args.limit_policy_breakpoint_summary.exists() else {}
    )
    fragility_audit = read_json(args.fragility_audit_summary) if args.fragility_audit_summary.exists() else {}
    economic_sample_audit = (
        read_json(args.economic_sample_audit_summary) if args.economic_sample_audit_summary.exists() else {}
    )

    spec = build_spec(
        args=args,
        selected=selected,
        low_summary_json=low_summary_json,
        orders=orders,
        trades=trades,
        paper_logger=paper_logger,
        live_audit=live_audit,
        sessions=sessions,
        features=features,
        queue_sensitivity=queue_sensitivity,
        limit_policy_breakpoint=limit_policy_breakpoint,
        fragility_audit=fragility_audit,
        economic_sample_audit=economic_sample_audit,
    )
    gates = build_gates(spec)
    artifacts = build_artifacts(args)

    spec_path = args.out_dir / "strategy_spec.json"
    gates_path = args.out_dir / "deployment_gates.csv"
    artifacts_path = args.out_dir / "artifact_manifest.csv"
    runbook_path = args.out_dir / "paper_trading_runbook.md"
    brief_path = args.out_dir / "current_strategy_brief.md"
    summary_path = args.out_dir / "strategy_package_summary.json"

    write_json(spec_path, spec)
    write_csv(gates_path, gates, ["gate", "status", "observed", "expected", "notes"])
    write_csv(artifacts_path, artifacts, ["artifact", "path", "role", "exists"])
    write_runbook(runbook_path, spec, gates)
    write_brief(brief_path, spec, gates)
    summary = {
        "strategy_id": spec["strategy_id"],
        "generated_at": spec["generated_at"],
        "deployment_status": spec["deployment_status"],
        "primary_policy": spec["execution"]["preferred_policy"],
        "hard_stress_metrics": spec["metrics"]["hard_stress"],
        "recent_metrics": spec["metrics"]["recent_30d"],
        "live_decision": spec["live_fill_gate"]["decision"],
        "fragility_audit": {
            "summary_json": spec["fragility_audit"]["summary_json"],
            "report": spec["fragility_audit"]["report"],
            "day_bootstrap_full_pass_probability": spec["fragility_audit"]["day_bootstrap"].get("prob_full_pass"),
            "trade_bootstrap_full_pass_probability": spec["fragility_audit"]["trade_bootstrap"].get("prob_full_pass"),
            "leave_one_day_failures": spec["fragility_audit"]["concentration"].get("leave_one_day_failures"),
        },
        "economic_sample_audit": {
            "summary_json": spec["economic_sample_audit"]["summary_json"],
            "report": spec["economic_sample_audit"]["report"],
            "raw_primary_gate_pass": spec["economic_sample_audit"]["current_low005"].get("raw_primary_gate_pass"),
            "economic_primary_gate_pass": spec["economic_sample_audit"]["current_low005"].get(
                "economic_primary_gate_pass"
            ),
            "full_tier_trades": spec["economic_sample_audit"]["current_low005"].get("full_tier_trades"),
            "min_effective_trades": spec["economic_sample_audit"].get("current_min_effective_trades"),
        },
        "outputs": {
            "strategy_spec": str(spec_path),
            "deployment_gates": str(gates_path),
            "artifact_manifest": str(artifacts_path),
            "paper_trading_runbook": str(runbook_path),
            "current_strategy_brief": str(brief_path),
        },
    }
    write_json(summary_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def select_summary_row(frame: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    found = frame[
        (pd.to_numeric(frame["low_scale"], errors="coerce") == args.low_scale)
        & (frame["policy"].astype(str) == args.policy)
        & (pd.to_numeric(frame["fill_through_cents"], errors="coerce") == args.fill_through_cents)
        & (pd.to_numeric(frame["exit_adverse_cents"], errors="coerce") == args.exit_adverse_cents)
    ]
    if len(found) != 1:
        raise ValueError(
            "Expected exactly one low-tier summary row for "
            f"low={args.low_scale}, policy={args.policy}, fill={args.fill_through_cents}, "
            f"exit_adv={args.exit_adverse_cents}; found {len(found)}"
        )
    return found.iloc[0].to_dict()


def build_spec(
    *,
    args: argparse.Namespace,
    selected: dict[str, Any],
    low_summary_json: dict[str, Any],
    orders: pd.DataFrame,
    trades: pd.DataFrame,
    paper_logger: dict[str, Any],
    live_audit: dict[str, Any],
    sessions: dict[str, Any],
    features: dict[str, Any],
    queue_sensitivity: dict[str, Any],
    limit_policy_breakpoint: dict[str, Any],
    fragility_audit: dict[str, Any],
    economic_sample_audit: dict[str, Any],
) -> dict[str, Any]:
    live_decision = live_audit.get("decision", {})
    live_gate = {
        "primary_policy": live_audit.get("primary_policy", args.policy),
        "defense_policy": live_audit.get("defense_policy", "original_patient_1c"),
        "min_live_orders": int(live_audit.get("min_live_orders", 20)),
        "min_live_touched": int(live_audit.get("min_live_touched", 5)),
        "queue_miss_margin": float(live_audit.get("queue_miss_margin", 0.05)),
        "queue_miss_warning_threshold": float(live_decision.get("queue_miss_warning_threshold", 0.0)),
        "decision": {
            "action": str(live_decision.get("action", "collect_live_fills_before_policy_change")),
            "reason": str(live_decision.get("reason", "")),
            "live_orders": int(live_decision.get("live_orders", 0)),
            "live_touched_orders": int(live_decision.get("live_touched_orders", 0)),
            "live_queue_miss_rate": float(live_decision.get("live_queue_miss_rate", 0.0)),
        },
        "shadow_full_tier_quality_audit": live_audit.get("live_shadow_full_tier_quality_audit", []),
    }
    live_ready = (
        live_gate["decision"]["live_orders"] >= live_gate["min_live_orders"]
        and live_gate["decision"]["live_touched_orders"] >= live_gate["min_live_touched"]
    )
    queue_ok = (
        live_ready
        and live_gate["decision"]["live_queue_miss_rate"] <= live_gate["queue_miss_warning_threshold"]
    )
    if queue_ok:
        deployment_status = "paper_ready_execution_sample_ok"
    elif live_ready:
        deployment_status = "paper_ready_execution_defense_required"
    else:
        deployment_status = "paper_ready_live_fill_sample_required"

    order_profile = summarize_orders(orders)
    trade_profile = summarize_trades(trades)
    low_scale_text = format_scale(args.low_scale)
    strategy_id = args.strategy_id.strip() or f"tqqq_uvxy_pre60_{low_scale_tag(args.low_scale)}_hybrid_v1"
    return {
        "strategy_id": strategy_id,
        "generated_at": datetime.now(UTC).isoformat(),
        "deployment_status": deployment_status,
        "objective": {
            "instrument": "TQQQ",
            "side": "short",
            "initial_capital": 20000.0,
            "commission_per_share_side": 0.03,
            "target_validation_win_rate": 0.60,
            "target_min_validation_trades": 50,
            "entry_preference": "limit_only",
            "future_function_policy": "forbidden",
        },
        "signal": {
            "selected_orders_file": str(args.orders),
            "source_orders": int(selected["source_orders"]),
            "placed_orders": int(selected["placed_orders"]),
            "filled_orders_under_hard_stress": int(selected["filled_orders"]),
            "side_counts": order_profile["side_counts"],
            "candidate_session_start": order_profile["session_start"],
            "candidate_session_end": order_profile["session_end"],
            "folds": order_profile["folds"],
            "full_scale_orders": order_profile["full_scale_orders"],
            "low_scale_orders": order_profile["low_scale_orders"],
            "uvxy_gate_downscaled_orders": order_profile["uvxy_gate_downscaled_orders"],
            "blocked_overlap_orders": int(selected["blocked_overlap_orders"]),
            "gate": {
                "name": "uvxy_path_pre60_close_pos_ge_pastq0.35_failto0.02",
                "feature": "uvxy_path_pre60_close_pos",
                "decision_time": "known by 09:29 ET, before regular-session signals",
                "threshold_scope": "expanding past selected orders only",
                "action_when_gate_fails": "downscale to the calibrated low tier",
                "calibrated_low_tier_scale": float(args.low_scale),
                "metadata_fail_scale_column": 0.02,
                "metadata_note": (
                    "Some upstream wf_* metadata may reflect earlier fail-scale experiments; "
                    f"this package uses the calibrated {low_scale_text} order file and hard-stress trades."
                ),
            },
        },
        "execution": {
            "preferred_policy": args.policy,
            "policy_description": (
                "Use the original limit for full-size orders; for low-tier orders, place the "
                "limit one cent more patient. Current selected orders are all short, so patient "
                "means one cent higher than the original short limit."
            ),
            "entry_fill_stress": {
                "fill_through_cents": float(args.fill_through_cents),
                "entry_participation_pct": 100.0,
                "min_fill_fraction": 1.0,
            },
            "exit_stress": {
                "exit_adverse_cents": float(args.exit_adverse_cents),
                "note": "Hard-stress metrics include 3c adverse exit pricing; paper logger sequence metrics do not.",
            },
            "paper_logger": paper_logger.get("outputs", {}),
            "paper_logger_policies": paper_logger.get("policies", []),
            "shadow_full_tier_quality_gate": paper_logger.get("shadow_full_tier_quality_gate", {}),
            "paper_probe": str(args.paper_probe),
        },
        "metrics": {
            "hard_stress": metrics_from_row(selected),
            "recent_30d": recent_metrics_from_row(selected),
            "all_sample": all_metrics_from_row(selected),
            "trade_outcomes": trade_profile["outcomes"],
            "trade_profile": trade_profile,
        },
        "queue_sensitivity": {
            "summary_json": str(args.queue_sensitivity_summary),
            "report": str(args.queue_sensitivity_report),
            "audit": queue_sensitivity.get("audit", {}),
            "current_reference": queue_sensitivity.get("current_reference", {}),
            "deterministic_fill_depth_rows": queue_sensitivity.get("deterministic_fill_depth_rows", []),
            "exit_adverse_rows": queue_sensitivity.get("exit_adverse_rows", []),
            "participation_frontier_rows": queue_sensitivity.get("participation_frontier_rows", []),
            "interpretation": (
                "Current 2c fill-through + 3c adverse-exit case passes, but 3c fill-through "
                "or 5c exit adverse fails the 60% validation win-rate/trade-count gate."
            ),
        },
        "limit_policy_queue_breakpoint": {
            "summary_json": str(args.limit_policy_breakpoint_summary),
            "report": str(args.limit_policy_breakpoint_report),
            "decision": str(args.limit_policy_breakpoint_decision),
            "audit": limit_policy_breakpoint.get("audit", {}),
            "policies": int(limit_policy_breakpoint.get("policies", 0)),
            "rows": int(limit_policy_breakpoint.get("rows", 0)),
            "top_rows": limit_policy_breakpoint.get("top_rows", [])[:20],
            "interpretation": (
                "No tested replacement limit policy passes at 3c fill-through + 3c adverse exit; "
                "making limits more aggressive increases fills but damages win rate and drawdown."
            ),
        },
        "fragility_audit": {
            "available": bool(fragility_audit),
            "summary_json": str(args.fragility_audit_summary),
            "report": str(args.fragility_audit_report),
            "audit": fragility_audit.get("audit", {}),
            "metrics": fragility_audit.get("metrics", {}),
            "trade_bootstrap": fragility_audit.get("bootstrap", {}).get("trade_resample", {}),
            "day_bootstrap": fragility_audit.get("bootstrap", {}).get("day_resample", {}),
            "concentration": fragility_audit.get("concentration", {}),
            "queue_breakpoints": fragility_audit.get("queue_breakpoints", {}),
            "interpretation": (
                "Net-PnL resampling is positive, but the 60% win-rate and 50-validation-trade "
                "promotion gate is thin. Treat queue deterioration and top-day concentration as "
                "promotion vetoes until live fill data proves otherwise."
            ),
        },
        "economic_sample_audit": {
            "available": bool(economic_sample_audit),
            "summary_json": str(args.economic_sample_audit_summary),
            "report": str(args.economic_sample_audit_report),
            "audit": economic_sample_audit.get("audit", {}),
            "current_low005": economic_sample_audit.get("current_low005", {}),
            "raw_primary_gate_pass_variants": economic_sample_audit.get("raw_primary_gate_pass_variants"),
            "economic_primary_gate_pass_variants": economic_sample_audit.get("economic_primary_gate_pass_variants"),
            "current_min_effective_trades": min_effective_trades(
                economic_sample_audit.get("current_low005", {})
            ),
            "interpretation": (
                "Raw validation trade count overstates economically meaningful sample when many added "
                "trades are micro-sized low-tier probes. Production promotion should require full-tier "
                "or effective-trade sample gates in addition to raw trade count."
            ),
        },
        "data": {
            "extended_session_klines": sessions.get("klines"),
            "extended_session_first": sessions.get("first_session"),
            "extended_session_last": sessions.get("last_session"),
            "extended_session_count": int(sessions.get("sessions", 0)),
            "extended_path_features": features.get("features"),
            "feature_first_session": features.get("first_session"),
            "feature_last_session": features.get("last_session"),
            "feature_sessions": int(features.get("sessions", 0)),
            "windows": {
                "prior_after_et": "previous RTH session 16:00-19:59, shifted to next decision session",
                "premarket_et": "same decision session 04:00-09:29",
                "pre60_et": "same decision session 08:30-09:29",
            },
            "no_future_audit": {
                **sessions.get("leak_safety", {}),
                **features.get("audit", {}),
                **low_summary_json.get("audit", {}),
            },
        },
        "live_fill_gate": live_gate,
        "reviews": {
            "recent_30d_trade_review_html": str(args.review_html),
            "recent_30d_trade_review_csv": str(args.review_csv),
            "recent_30d_daily_pnl_svg": str(args.daily_pnl_svg),
            "recent_30d_daily_pnl_csv": str(args.daily_pnl_csv),
            "extended_session_review_html": str(args.extended_review_html),
        },
        "decision_records": {
            "low_tier_execution_monitoring_decision": str(args.decision_report),
            "hybrid_limit_placement_decision": str(args.limit_decision),
            "extended_time_kline_findings": str(args.extended_findings),
        },
        "known_limits": {
            "production_promotion_blocker": "live touched-vs-filled sample is empty",
            "queue_model_risk": "touch in 1m bars is not the same as a broker queue fill",
            "low_tier_rounding_risk": (
                f"{low_scale_text} scale produces tiny orders; intended and submitted quantity must match before trusting PnL."
            ),
            "behavioral_correlation_risk": "UVXY premarket regime is a behavioral filter, not a deterministic hedge.",
        },
    }


def summarize_orders(orders: pd.DataFrame) -> dict[str, Any]:
    scales = pd.to_numeric(orders["wf_position_scale"], errors="coerce")
    downscaled = truthy_series(orders.get("wf_ext_open_path_gate_downscaled", pd.Series([], dtype=object)))
    return {
        "side_counts": {str(k): int(v) for k, v in orders["side"].value_counts().sort_index().items()},
        "session_start": str(orders["session_date"].astype(str).min()),
        "session_end": str(orders["session_date"].astype(str).max()),
        "folds": int(pd.to_numeric(orders.get("wf_fold", pd.Series(dtype=float)), errors="coerce").nunique()),
        "full_scale_orders": int((scales >= 0.5).sum()),
        "low_scale_orders": int((scales < 0.5).sum()),
        "uvxy_gate_downscaled_orders": int(downscaled.sum()) if len(downscaled) else 0,
    }


def summarize_trades(trades: pd.DataFrame) -> dict[str, Any]:
    pnl = pd.to_numeric(trades["net_pnl"], errors="coerce").fillna(0.0)
    session_dates = trades["session_date"].astype(str)
    daily = trades.assign(_pnl=pnl, _session=session_dates).groupby("_session", as_index=False)["_pnl"].sum()
    hold = pd.to_numeric(trades.get("hold_minutes", pd.Series(dtype=float)), errors="coerce")
    return {
        "trades": int(len(trades)),
        "session_start": str(session_dates.min()) if len(session_dates) else "",
        "session_end": str(session_dates.max()) if len(session_dates) else "",
        "days": int(daily.shape[0]),
        "outcomes": {str(k): int(v) for k, v in trades["outcome"].value_counts().sort_index().items()},
        "worst_trade": round(float(pnl.min()), 4) if len(pnl) else math.nan,
        "best_trade": round(float(pnl.max()), 4) if len(pnl) else math.nan,
        "worst_day": round(float(daily["_pnl"].min()), 4) if len(daily) else math.nan,
        "avg_hold_minutes": round(float(hold.mean()), 4) if len(hold.dropna()) else math.nan,
        "max_hold_minutes": round(float(hold.max()), 4) if len(hold.dropna()) else math.nan,
    }


def metrics_from_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "validation_trades": int(row["validation_trades"]),
        "validation_win_rate": float(row["validation_win_rate"]),
        "validation_total_net_pnl": float(row["validation_total_net_pnl"]),
        "validation_max_drawdown": float(row["validation_max_drawdown"]),
        "validation_worst_day": float(row["validation_worst_day"]),
        "validation_profit_factor": float(row["validation_profit_factor"]),
        "validation_payoff_ratio": float(row["validation_payoff_ratio"]),
        "validation_avg_shares": float(row["validation_avg_shares"]),
        "validation_target_exit_pct": float(row["validation_target_exit_pct"]),
        "validation_stop_exit_pct": float(row["validation_stop_exit_pct"]),
        "validation_time_exit_pct": float(row["validation_time_exit_pct"]),
        "manufacturing_pass": bool(row["manufacturing_pass"]),
    }


def recent_metrics_from_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "recent_trades": int(row["recent_trades"]),
        "recent_win_rate": float(row["recent_win_rate"]),
        "recent_total_net_pnl": float(row["recent_total_net_pnl"]),
        "recent_max_drawdown": float(row["recent_max_drawdown"]),
        "recent_worst_day": float(row["recent_worst_day"]),
        "recent_avg_shares": float(row["recent_avg_shares"]),
        "recent_target_exit_pct": float(row["recent_target_exit_pct"]),
        "recent_stop_exit_pct": float(row["recent_stop_exit_pct"]),
        "recent_time_exit_pct": float(row["recent_time_exit_pct"]),
    }


def all_metrics_from_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "all_trades": int(row["all_trades"]),
        "all_win_rate": float(row["all_win_rate"]),
        "all_total_net_pnl": float(row["all_total_net_pnl"]),
        "all_max_drawdown": float(row["all_max_drawdown"]),
        "all_worst_day": float(row["all_worst_day"]),
    }


def build_gates(spec: dict[str, Any]) -> list[dict[str, Any]]:
    hard = spec["metrics"]["hard_stress"]
    recent = spec["metrics"]["recent_30d"]
    live = spec["live_fill_gate"]
    live_decision = live["decision"]
    no_future = spec["data"]["no_future_audit"]
    queue_current = spec.get("queue_sensitivity", {}).get("current_reference", {})
    queue_current_pass = bool(queue_current.get("manufacturing_pass", False))
    economic = spec.get("economic_sample_audit", {})
    economic_current = economic.get("current_low005", {})
    rows = [
        gate("limit_entry_only", True, spec["execution"]["preferred_policy"], "limit-only policy", ""),
        gate("hard_stress_manufacturing_pass", bool(hard["manufacturing_pass"]), hard["validation_total_net_pnl"], "pass", "2c fill-through + 3c exit adverse"),
        gate("validation_min_trades", hard["validation_trades"] >= 50, hard["validation_trades"], ">= 50", ""),
        gate("validation_win_rate", hard["validation_win_rate"] >= 0.60, f"{hard['validation_win_rate']:.3%}", ">= 60.000%", ""),
        gate("validation_net_positive", hard["validation_total_net_pnl"] > 0, f"${hard['validation_total_net_pnl']:.2f}", "> $0", ""),
        gate("recent_30d_net_positive", recent["recent_total_net_pnl"] > 0, f"${recent['recent_total_net_pnl']:.2f}", "> $0", ""),
        gate("queue_sensitivity_current_pass", queue_current_pass, queue_current.get("scenario_key", ""), "current 2c/3c queue stress passes", ""),
        gate("extended_features_no_future", bool(no_future.get("overall_no_future_function_pass", False)), no_future.get("overall_no_future_function_pass", ""), "true", ""),
        gate("premarket_known_before_open", bool(no_future.get("premarket_features_known_by_0929_et", False)), no_future.get("premarket_features_known_by_0929_et", ""), "true", ""),
        gate("prior_after_shifted", bool(no_future.get("prior_after_shifted_to_next_rth_session", False)), no_future.get("prior_after_shifted_to_next_rth_session", ""), "true", ""),
    ]
    if economic.get("available"):
        rows.append(
            gate(
                "economic_effective_sample_gate",
                bool(economic_current.get("economic_primary_gate_pass", False)),
                (
                    f"full={int(economic_current.get('full_tier_trades', 0))}, "
                    f"effective={float(economic.get('current_min_effective_trades') or 0.0):.1f}"
                ),
                "full-tier >= 50 or effective trades >= 50",
                "production gate; raw trade count includes micro-sized low-tier probes",
            )
        )
    rows.extend(
        [
        gate("live_orders_minimum", live_decision["live_orders"] >= live["min_live_orders"], live_decision["live_orders"], f">= {live['min_live_orders']}", "paper/live sample required before production"),
        gate("live_touched_orders_minimum", live_decision["live_touched_orders"] >= live["min_live_touched"], live_decision["live_touched_orders"], f">= {live['min_live_touched']}", "paper/live sample required before production"),
        gate(
            "live_queue_miss_ok",
            live_decision["live_orders"] >= live["min_live_orders"]
            and live_decision["live_touched_orders"] >= live["min_live_touched"]
            and live_decision["live_queue_miss_rate"] <= live["queue_miss_warning_threshold"],
            f"{live_decision['live_queue_miss_rate']:.1%}",
            f"<= {live['queue_miss_warning_threshold']:.1%} after sample gate",
            "historical warning threshold includes 5pp margin",
        ),
        ]
    )
    return rows


def gate(name: str, passed: bool, observed: Any, expected: Any, notes: str) -> dict[str, Any]:
    return {
        "gate": name,
        "status": "pass" if passed else "pending",
        "observed": observed,
        "expected": expected,
        "notes": notes,
    }


def build_artifacts(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = [
        ("low_summary_csv", args.low_summary_csv, "hard-stress low-tier calibration table"),
        ("low_summary_json", args.low_summary_json, "low-tier calibration audit and metadata"),
        ("orders", args.orders, "current selected/calibrated order file"),
        ("trades", args.trades, "hard-stress replay trades"),
        ("recent_30d_trade_review_html", args.review_html, "per-trade K-line review page"),
        ("recent_30d_trade_review_csv", args.review_csv, "recent trade review table"),
        ("recent_30d_daily_pnl_svg", args.daily_pnl_svg, "recent daily PnL chart"),
        ("recent_30d_daily_pnl_csv", args.daily_pnl_csv, "recent daily PnL table"),
        ("paper_logger", args.paper_logger, "paper logger summary"),
        ("paper_probe", args.paper_probe, "order-level live fill logging template source"),
        ("live_audit", args.live_audit, "current live fill audit summary"),
        ("session_summary", args.session_summary, "extended-hours k-line summary"),
        ("feature_summary", args.feature_summary, "extended path feature summary"),
        ("extended_findings", args.extended_findings, "extended-hours findings report"),
        ("extended_review_html", args.extended_review_html, "recent extended-hours K-line review"),
        ("decision_report", args.decision_report, "current monitoring decision record"),
        ("limit_decision", args.limit_decision, "hybrid limit placement decision record"),
        ("queue_sensitivity_summary", args.queue_sensitivity_summary, "current strategy queue/fill sensitivity summary"),
        ("queue_sensitivity_report", args.queue_sensitivity_report, "human-readable queue/fill sensitivity report"),
        ("limit_policy_breakpoint_summary", args.limit_policy_breakpoint_summary, "limit policy scan across queue-depth breakpoints"),
        ("limit_policy_breakpoint_report", args.limit_policy_breakpoint_report, "human-readable limit policy breakpoint scan"),
        ("limit_policy_breakpoint_decision", args.limit_policy_breakpoint_decision, "decision note for 3c queue-depth policy failure"),
        ("fragility_audit_summary", args.fragility_audit_summary, "bootstrap/concentration fragility summary"),
        ("fragility_audit_report", args.fragility_audit_report, "human-readable bootstrap/concentration fragility report"),
        ("economic_sample_audit_summary", args.economic_sample_audit_summary, "economically weighted sample audit summary"),
        ("economic_sample_audit_report", args.economic_sample_audit_report, "human-readable economic sample audit report"),
    ]
    return [
        {"artifact": name, "path": str(path), "role": role, "exists": bool(Path(path).exists())}
        for name, path, role in rows
    ]


def write_runbook(path: Path, spec: dict[str, Any], gates: list[dict[str, Any]]) -> None:
    live = spec["live_fill_gate"]
    hard = spec["metrics"]["hard_stress"]
    recent = spec["metrics"]["recent_30d"]
    queue_rows = spec["queue_sensitivity"]["deterministic_fill_depth_rows"]
    queue_3c = next((row for row in queue_rows if float(row.get("fill_through_cents", 0.0)) == 3.0), {})
    fragility = spec.get("fragility_audit", {})
    day_boot = fragility.get("day_bootstrap", {})
    trade_boot = fragility.get("trade_bootstrap", {})
    concentration = fragility.get("concentration", {})
    economic = spec.get("economic_sample_audit", {})
    economic_current = economic.get("current_low005", {})
    low_scale_text = format_scale(spec["signal"]["gate"]["calibrated_low_tier_scale"])
    refresh_script = refresh_script_for_low_scale(spec["signal"]["gate"]["calibrated_low_tier_scale"])
    worksheet_script = worksheet_script_for_low_scale(spec["signal"]["gate"]["calibrated_low_tier_scale"])
    live_import_dir = ROOT_DIR / "data/research" / f"{spec['strategy_id'].removesuffix('_v1')}_live_fill_import_v1"
    refresh_dir = refresh_dir_for_low_scale(spec["signal"]["gate"]["calibrated_low_tier_scale"])
    worksheet_dir = worksheet_dir_for_low_scale(spec["signal"]["gate"]["calibrated_low_tier_scale"])
    lines = [
        f"# TQQQ UVXY Pre60 Low-{low_scale_text} Hybrid Paper Runbook",
        "",
        "## Current Decision",
        "",
        f"- strategy: `{spec['strategy_id']}`",
        f"- status: `{spec['deployment_status']}`",
        f"- preferred policy: `{spec['execution']['preferred_policy']}`",
        f"- hard stress: 2c entry trade-through + 3c adverse exit",
        f"- validation: {hard['validation_trades']} trades, {hard['validation_win_rate']:.1%} win, ${hard['validation_total_net_pnl']:,.2f} net",
        f"- recent 30d: {recent['recent_trades']} trades, {recent['recent_win_rate']:.1%} win, ${recent['recent_total_net_pnl']:,.2f} net",
        f"- queue break point: 3c fill-through gives {int(queue_3c.get('validation_trades', 0))} validation trades, {float(queue_3c.get('validation_win_rate', 0.0)):.1%} win, pass `{bool(queue_3c.get('manufacturing_pass', False))}`",
        "- this is paper-ready, not production-ready, until live touched-vs-filled gates pass",
        "",
        "## Trading Rule",
        "",
        "- Trade only TQQQ short intraday scalp candidates already selected by the causal order file.",
        "- Enter with limit orders only.",
        "- Use the original limit for full-size orders.",
        "- For low-tier orders, place the limit one cent more patient; current orders are short, so that is one cent higher.",
        f"- Size full-tier orders at 1.00 and low-tier orders at {low_scale_text} of the calibrated base quantity.",
        "- Use the UVXY pre60 close-position gate as a sizing brake, not as a separate new entry signal.",
        "- Track the shadow full-tier quality gate in the paper logger; it is monitoring-only and must not block orders yet.",
        "- Do not use daily best-score selection or any future same-day ranking.",
        "",
        "## Shadow Quality Gate",
        "",
        f"- gate: `{spec['execution']['shadow_full_tier_quality_gate'].get('gate_name', '')}`",
        f"- feature: `{spec['execution']['shadow_full_tier_quality_gate'].get('feature', '')}`",
        f"- full-tier orders: {spec['execution']['shadow_full_tier_quality_gate'].get('full_tier_orders', 0)}",
        f"- would-block full-tier orders: {spec['execution']['shadow_full_tier_quality_gate'].get('would_block_full_tier_orders', 0)}",
        "- current action: log pass/fail and would-block only; do not alter submitted orders from this field",
        "- promotion requirement: fresh paper/live sample must show the would-block group has worse execution or PnL without shrinking validation below the trade-count floor",
        "",
        "## Live Fill Logging",
        "",
        f"- primary policy: `{live['primary_policy']}`",
        f"- defense policy: `{live['defense_policy']}`",
        f"- minimum live orders: {live['min_live_orders']}",
        f"- minimum touched orders: {live['min_live_touched']}",
        f"- queue miss warning threshold: {live['queue_miss_warning_threshold']:.1%}",
        "- record intended qty, submitted qty, submitted limit, touched/not touched, filled qty, average fill, first/last fill time, cancel time, and cancel reason",
        "- if submitted quantity differs from intended quantity, treat backtest sizing evidence as untrusted until fixed",
        "- if live touched-but-unfilled rate exceeds the threshold after the sample gate, keep patient execution and reduce or disable low-tier orders",
        "- if live behavior resembles 3c trade-through or worse, do not chase fills with aggressive limits; pause promotion and start a new signal branch",
        "",
        "## Execution Worksheet",
        "",
        "- `active_execution_worksheet.csv` is the compact live-fill work surface for the current policy.",
        "- Use it for broker/paper reconciliation; import still writes into the paper order probe through `import_tqqq_live_fills.py`.",
        "- The worksheet sorts newest sessions first and includes only the fields needed to submit, observe, and audit limit orders.",
        "",
        "## Commands",
        "",
        "```bash",
        f".venv/bin/python {worksheet_script.relative_to(ROOT_DIR)} \\",
        f"  --probe {spec['execution']['paper_probe']} \\",
        f"  --out-dir {worksheet_dir} \\",
        f"  --policy {spec['execution']['preferred_policy']}",
        "",
        ".venv/bin/python scripts/import_tqqq_live_fills.py \\",
        f"  --probe {spec['execution']['paper_probe']} \\",
        f"  --import-csv {path.parent / 'live_fill_import_template.csv'} \\",
        f"  --audit-dir {live_import_dir} \\",
        f"  --template-policy {spec['execution']['preferred_policy']} \\",
        "  --create-template",
        "",
        ".venv/bin/python scripts/import_tqqq_live_fills.py \\",
        f"  --probe {spec['execution']['paper_probe']} \\",
        f"  --import-csv {path.parent / 'live_fill_import_template.csv'} \\",
        f"  --audit-dir {live_import_dir}",
        "",
        ".venv/bin/python scripts/import_tqqq_live_fills.py \\",
        f"  --probe {spec['execution']['paper_probe']} \\",
        f"  --import-csv {path.parent / 'live_fill_import_template.csv'} \\",
        f"  --audit-dir {live_import_dir} \\",
        "  --write --refresh \\",
        f"  --refresh-script {refresh_script} \\",
        f"  --refresh-summary {refresh_dir / 'refresh_summary.json'} \\",
        f"  --refresh-report {refresh_dir / 'refresh_report.md'}",
        "",
        f".venv/bin/python {refresh_script.relative_to(ROOT_DIR)}",
        "```",
        "",
        "## Gates",
        "",
        "| gate | status | observed | expected | notes |",
        "|---|---|---:|---|---|",
    ]
    if fragility.get("available"):
        insert_at = lines.index("## Trading Rule")
        lines[insert_at:insert_at] = [
            "## Fragility Read",
            "",
            f"- trade bootstrap full-pass probability: {float(trade_boot.get('prob_full_pass', 0.0)):.1%}",
            f"- day bootstrap full-pass probability: {float(day_boot.get('prob_full_pass', 0.0)):.1%}",
            f"- leave-one-day gate failures: {int(concentration.get('leave_one_day_failures', 0))}",
            f"- top 1 day contribution: ${float(concentration.get('top_1_day_net_pnl', 0.0)):,.2f} ({float(concentration.get('top_1_day_pct_of_total', 0.0)):.1%} of validation net)",
            "- read: keep collecting live fills; do not promote if live queue behavior resembles the failed 3c fill-through boundary",
            "",
        ]
    if economic.get("available"):
        insert_at = lines.index("## Trading Rule")
        lines[insert_at:insert_at] = [
            "## Economic Sample Read",
            "",
            f"- raw validation trades: {int(economic_current.get('raw_trades', 0))}",
            f"- full-tier validation trades: {int(economic_current.get('full_tier_trades', 0))}",
            f"- low-tier raw-trade share: {float(economic_current.get('low_tier_pct_of_raw_trades', 0.0)):.1%}",
            f"- low-tier notional share: {float(economic_current.get('low_tier_pct_of_notional', 0.0)):.1%}",
            f"- minimum effective trades: {float(economic.get('current_min_effective_trades') or 0.0):.1f}",
            f"- economic primary gate: `{bool(economic_current.get('economic_primary_gate_pass', False))}`",
            "- read: raw trade count is a research gate only; production needs full-tier or effective-sample confirmation",
            "",
        ]
    for row in gates:
        lines.append(f"| `{row['gate']}` | {row['status']} | {row['observed']} | {row['expected']} | {row['notes']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_brief(path: Path, spec: dict[str, Any], gates: list[dict[str, Any]]) -> None:
    hard = spec["metrics"]["hard_stress"]
    recent = spec["metrics"]["recent_30d"]
    queue_rows = spec["queue_sensitivity"]["deterministic_fill_depth_rows"]
    queue_3c = next((row for row in queue_rows if float(row.get("fill_through_cents", 0.0)) == 3.0), {})
    fragility = spec.get("fragility_audit", {})
    day_boot = fragility.get("day_bootstrap", {})
    trade_boot = fragility.get("trade_bootstrap", {})
    concentration = fragility.get("concentration", {})
    economic = spec.get("economic_sample_audit", {})
    economic_current = economic.get("current_low005", {})
    pending = [row["gate"] for row in gates if row["status"] != "pass"]
    lines = [
        "# Current TQQQ Strategy Brief",
        "",
        "Conclusion: keep this as the active paper-primary candidate, not a production strategy.",
        "",
        "Mechanism: a causal intraday short-scalp selector is filtered by extended-hours context; UVXY pre60 close-position and low-tier sizing reduce notional in weaker states, while limit placement is stressed as a manufacturing problem.",
        "Shadow gate: UVXY pre60 close-position is now logged as a full-tier quality monitor, but it is not a live blocking rule.",
        "",
        f"Hard-stress result: {hard['validation_trades']} validation trades, {hard['validation_win_rate']:.1%} win, ${hard['validation_total_net_pnl']:,.2f} net, max DD -${abs(hard['validation_max_drawdown']):,.2f}.",
        f"Recent 30d result: {recent['recent_trades']} trades, {recent['recent_win_rate']:.1%} win, ${recent['recent_total_net_pnl']:,.2f} net.",
        f"Queue break point: 3c fill-through drops to {int(queue_3c.get('validation_trades', 0))} validation trades, {float(queue_3c.get('validation_win_rate', 0.0)):.1%} win, so current edge has 2c but not 3c queue-depth room.",
        "",
        "Main hidden risk: 1m bar touch is not a broker fill; the mark is still a story until the live queue proves it.",
        "",
        "Pending gates: " + (", ".join(f"`{item}`" for item in pending) if pending else "none"),
    ]
    if fragility.get("available"):
        lines.insert(
            11,
            f"Fragility: trade bootstrap full-pass probability {float(trade_boot.get('prob_full_pass', 0.0)):.1%}; "
            f"day bootstrap full-pass probability {float(day_boot.get('prob_full_pass', 0.0)):.1%}; "
            f"leave-one-day gate failures {int(concentration.get('leave_one_day_failures', 0))}.",
        )
    if economic.get("available"):
        lines.insert(
            12 if fragility.get("available") else 11,
            f"Economic sample: raw validation trades {int(economic_current.get('raw_trades', 0))}, "
            f"full-tier trades {int(economic_current.get('full_tier_trades', 0))}, "
            f"minimum effective trades {float(economic.get('current_min_effective_trades') or 0.0):.1f}; "
            f"economic primary gate `{bool(economic_current.get('economic_primary_gate_pass', False))}`.",
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def truthy_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def format_scale(value: Any) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def low_scale_tag(value: Any) -> str:
    text = format_scale(value)
    if text.startswith("0."):
        return "low" + text[2:]
    return "low" + text.replace(".", "p")


def refresh_script_for_low_scale(value: Any) -> Path:
    candidate = ROOT_DIR / "scripts" / f"refresh_tqqq_uvxy_pre60_{low_scale_tag(value)}_hybrid_state.py"
    if candidate.exists():
        return candidate
    return ROOT_DIR / "scripts/refresh_tqqq_uvxy_pre60_low001_hybrid_state.py"


def refresh_dir_for_low_scale(value: Any) -> Path:
    tag = low_scale_tag(value)
    if tag == "low005":
        return ROOT_DIR / "data/research/tqqq_uvxy_pre60_low005_hybrid_strategy_refresh_polygon_v1"
    return ROOT_DIR / "data/research" / f"tqqq_uvxy_pre60_{tag}_hybrid_strategy_refresh_v1"


def worksheet_script_for_low_scale(value: Any) -> Path:
    candidate = ROOT_DIR / "scripts" / f"build_tqqq_{low_scale_tag(value)}_execution_worksheet.py"
    if candidate.exists():
        return candidate
    if low_scale_tag(value) == "low005":
        return ROOT_DIR / "scripts/build_tqqq_low005_execution_worksheet.py"
    return ROOT_DIR / "scripts/build_tqqq_low005_execution_worksheet.py"


def worksheet_dir_for_low_scale(value: Any) -> Path:
    tag = low_scale_tag(value)
    if tag == "low005":
        return ROOT_DIR / "data/research/tqqq_uvxy_pre60_low005_hybrid_execution_worksheet_v1"
    return ROOT_DIR / "data/research" / f"tqqq_uvxy_pre60_{tag}_hybrid_execution_worksheet_v1"


def min_effective_trades(row: dict[str, Any]) -> float | None:
    values = [
        row.get("shares_effective_trades"),
        row.get("notional_effective_trades"),
        row.get("scale_effective_trades"),
    ]
    numeric = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            numeric.append(number)
    return min(numeric) if numeric else None


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_native(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


if __name__ == "__main__":
    raise SystemExit(main())
