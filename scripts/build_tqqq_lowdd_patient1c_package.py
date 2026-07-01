from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_lowdd_patient1c_strategy_package_v2"
DEFAULT_BLEND_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_blend_sizing_lowdd_fixedseed_patched_20260626_v1"
    / "blend_position_sizing_summary.csv"
)
DEFAULT_PLACEMENT_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_blend_lowdd_limit_placement_fixedseed_patched_20260626_v1"
    / "limit_placement_summary.csv"
)
DEFAULT_SELECTOR_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_walkforward_limit_path_selector_regime_mix_stress5c_fillthrough1c_fixedseed_patched_20260626_v1"
    / "walkforward_selector_summary.json"
)
DEFAULT_SELECTED_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_blend_sizing_lowdd_fixedseed_patched_20260626_v1"
    / "blend_ro1_00_vol0_75_eh0_00_midq0_35_hiq0_40_full1_00_mid0_35_low0_10_orders.csv"
)
DEFAULT_GAP_SUMMARY = ROOT_DIR / "data/research/tqqq_yfinance_gap_patch_20260626_v1/gap_patch_summary.json"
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
DEFAULT_RECENT_REVIEW_DIR = ROOT_DIR / "data/research/tqqq_recent_review_fixedseed_patched_20260626_v1"
DEFAULT_EXTENDED_REVIEW_HTML = (
    ROOT_DIR
    / "data/research/tqqq_extended_session_klines_patched_20260626_v1"
    / "recent_30d_extended_session_review.html"
)
DEFAULT_EXTENDED_RECENT_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_extended_session_klines_patched_20260626_v1"
    / "recent_30d_extended_session_summary.csv"
)
DEFAULT_PATIENT_REVIEW_HTML = DEFAULT_RECENT_REVIEW_DIR / "patient1c_hard_recent_30d_trade_review.html"
DEFAULT_PATIENT_DAILY_PNL = DEFAULT_RECENT_REVIEW_DIR / "patient1c_hard_recent_30d_daily_pnl.svg"
DEFAULT_ORIGINAL_REVIEW_HTML = DEFAULT_RECENT_REVIEW_DIR / "original_limit_recent_30d_trade_review.html"
DEFAULT_ORIGINAL_DAILY_PNL = DEFAULT_RECENT_REVIEW_DIR / "original_limit_recent_30d_daily_pnl.svg"
DEFAULT_EXTENDED_DIAGNOSTICS_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_extended_time_regime_diagnostics_fixedseed_patched_20260626_v1"
    / "extended_time_regime_diagnostics_summary.json"
)
DEFAULT_EXTENDED_DIAGNOSTICS_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_extended_time_regime_diagnostics_fixedseed_patched_20260626_v1"
    / "extended_time_regime_diagnostics_report.md"
)
DEFAULT_LOW_ZERO_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_zero_defense_fixedseed_patched_20260626_v1"
    / "low_tier_zero_defense_summary.json"
)
DEFAULT_LOW_ZERO_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_zero_defense_fixedseed_patched_20260626_v1"
    / "low_tier_zero_defense_report.md"
)
DEFAULT_LOW_ZERO_PLACEMENT_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_zero_limit_placement_fixedseed_patched_20260626_v1"
    / "limit_placement_summary.csv"
)
DEFAULT_LOW_ZERO_PLACEMENT_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_zero_limit_placement_fixedseed_patched_20260626_v1"
    / "limit_placement_report.md"
)
DEFAULT_LOW_SCALE_CALIBRATION_SUMMARY_JSON = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_scale_calibration_fixedseed_patched_20260626_v1"
    / "low_tier_scale_calibration_summary.json"
)
DEFAULT_LOW_SCALE_CALIBRATION_SUMMARY_CSV = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_scale_calibration_fixedseed_patched_20260626_v1"
    / "low_tier_scale_calibration_summary.csv"
)
DEFAULT_LOW_SCALE_CALIBRATION_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_scale_calibration_fixedseed_patched_20260626_v1"
    / "low_tier_scale_calibration_report.md"
)
DEFAULT_LOW02_REVIEW_HTML = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_scale_calibration_fixedseed_patched_20260626_v1"
    / "low_scale_0p02_patient1c_hard_recent_30d_trade_review.html"
)
DEFAULT_LOW02_REVIEW_CSV = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_scale_calibration_fixedseed_patched_20260626_v1"
    / "low_scale_0p02_patient1c_hard_recent_30d_trade_review.csv"
)
DEFAULT_LOW02_DAILY_PNL = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_scale_calibration_fixedseed_patched_20260626_v1"
    / "low_scale_0p02_patient1c_hard_recent_30d_daily_pnl.svg"
)
DEFAULT_LOW02_DAILY_PNL_CSV = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_scale_calibration_fixedseed_patched_20260626_v1"
    / "low_scale_0p02_patient1c_hard_recent_30d_daily_pnl.csv"
)
DEFAULT_OPEN_PATH_GATE_SUMMARY_JSON = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "extended_open_path_sizing_gate_summary.json"
)
DEFAULT_OPEN_PATH_GATE_SUMMARY_CSV = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "extended_open_path_sizing_gate_summary.csv"
)
DEFAULT_OPEN_PATH_GATE_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "extended_open_path_sizing_gate_report.md"
)
DEFAULT_OPEN_PATH_GATE_REVIEW_HTML = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "uvxy_pre60_closepos_gate_recent_30d_trade_review.html"
)
DEFAULT_OPEN_PATH_GATE_REVIEW_CSV = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "uvxy_pre60_closepos_gate_recent_30d_trade_review.csv"
)
DEFAULT_OPEN_PATH_GATE_DAILY_PNL = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "uvxy_pre60_closepos_gate_recent_30d_daily_pnl.svg"
)
DEFAULT_OPEN_PATH_GATE_DAILY_PNL_CSV = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "uvxy_pre60_closepos_gate_recent_30d_daily_pnl.csv"
)
DEFAULT_OPEN_PATH_GATE_STRESS_SUMMARY_JSON = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_manufacturing_stress_patched_20260626_v1"
    / "open_path_gate_manufacturing_stress_summary.json"
)
DEFAULT_OPEN_PATH_GATE_STRESS_SUMMARY_CSV = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_manufacturing_stress_patched_20260626_v1"
    / "open_path_gate_manufacturing_stress_summary.csv"
)
DEFAULT_OPEN_PATH_GATE_STRESS_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_manufacturing_stress_patched_20260626_v1"
    / "open_path_gate_manufacturing_stress_report.md"
)
DEFAULT_OPEN_PATH_GATE_STABILITY_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_stability_audit_patched_20260626_v1"
    / "open_path_gate_stability_audit_summary.json"
)
DEFAULT_OPEN_PATH_GATE_STABILITY_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_stability_audit_patched_20260626_v1"
    / "open_path_gate_stability_audit_report.md"
)
DEFAULT_OPEN_PATH_GATE_STABILITY_RANK_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_stability_rank_patched_20260626_v1"
    / "open_path_gate_stability_rank_summary.json"
)
DEFAULT_OPEN_PATH_GATE_STABILITY_RANK_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_stability_rank_patched_20260626_v1"
    / "open_path_gate_stability_rank_report.md"
)
DEFAULT_OPENING_CONTEXT_SUMMARY_JSON = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_sizing_gates_patched_20260626_v1"
    / "opening_context_sizing_gate_summary.json"
)
DEFAULT_OPENING_CONTEXT_SUMMARY_CSV = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_sizing_gates_patched_20260626_v1"
    / "opening_context_sizing_gate_summary.csv"
)
DEFAULT_OPENING_CONTEXT_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_sizing_gates_patched_20260626_v1"
    / "opening_context_sizing_gate_report.md"
)
DEFAULT_OPENING_CONTEXT_STRESS_SUMMARY_JSON = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_manufacturing_stress_patched_20260626_v1"
    / "open_path_gate_manufacturing_stress_summary.json"
)
DEFAULT_OPENING_CONTEXT_STRESS_SUMMARY_CSV = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_manufacturing_stress_patched_20260626_v1"
    / "open_path_gate_manufacturing_stress_summary.csv"
)
DEFAULT_OPENING_CONTEXT_STRESS_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_manufacturing_stress_patched_20260626_v1"
    / "open_path_gate_manufacturing_stress_report.md"
)
DEFAULT_OPENING_CONTEXT_STABILITY_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_gate_stability_audit_patched_20260626_v1"
    / "open_path_gate_stability_audit_summary.json"
)
DEFAULT_OPENING_CONTEXT_STABILITY_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_gate_stability_audit_patched_20260626_v1"
    / "open_path_gate_stability_audit_report.md"
)
DEFAULT_OPENING_QQQ_BAR_SUMMARY_JSON = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_qqq_bar_q80_hard002_export_v1"
    / "opening_context_sizing_gate_summary.json"
)
DEFAULT_OPENING_QQQ_BAR_SUMMARY_CSV = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_qqq_bar_q80_hard002_export_v1"
    / "opening_context_sizing_gate_summary.csv"
)
DEFAULT_OPENING_QQQ_BAR_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_opening_context_qqq_bar_q80_hard002_export_v1"
    / "opening_context_sizing_gate_report.md"
)
DEFAULT_OPENING_QQQ_BAR_STRESS_SUMMARY_JSON = (
    ROOT_DIR
    / "data/research/tqqq_opening_qqq_bar_q80_hard002_manufacturing_stress_v1"
    / "open_path_gate_manufacturing_stress_summary.json"
)
DEFAULT_OPENING_QQQ_BAR_STRESS_SUMMARY_CSV = (
    ROOT_DIR
    / "data/research/tqqq_opening_qqq_bar_q80_hard002_manufacturing_stress_v1"
    / "open_path_gate_manufacturing_stress_summary.csv"
)
DEFAULT_OPENING_QQQ_BAR_STRESS_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_opening_qqq_bar_q80_hard002_manufacturing_stress_v1"
    / "open_path_gate_manufacturing_stress_report.md"
)
DEFAULT_OPENING_QQQ_BAR_STABILITY_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_opening_qqq_bar_q80_hard002_stability_audit_v1"
    / "open_path_gate_stability_audit_summary.json"
)
DEFAULT_OPENING_QQQ_BAR_STABILITY_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_opening_qqq_bar_q80_hard002_stability_audit_v1"
    / "open_path_gate_stability_audit_report.md"
)
DEFAULT_OPENING_QQQ_BAR_REVIEW_HTML = (
    ROOT_DIR
    / "data/research/tqqq_opening_qqq_bar_q80_hard002_manufacturing_stress_v1"
    / "opening_qqq_bar_q80_hard002_recent_30d_trade_review.html"
)
DEFAULT_OPENING_QQQ_BAR_REVIEW_CSV = (
    ROOT_DIR
    / "data/research/tqqq_opening_qqq_bar_q80_hard002_manufacturing_stress_v1"
    / "opening_qqq_bar_q80_hard002_recent_30d_trade_review.csv"
)
DEFAULT_OPENING_QQQ_BAR_DAILY_PNL = (
    ROOT_DIR
    / "data/research/tqqq_opening_qqq_bar_q80_hard002_manufacturing_stress_v1"
    / "opening_qqq_bar_q80_hard002_recent_30d_daily_pnl.svg"
)
DEFAULT_OPENING_QQQ_BAR_DAILY_PNL_CSV = (
    ROOT_DIR
    / "data/research/tqqq_opening_qqq_bar_q80_hard002_manufacturing_stress_v1"
    / "opening_qqq_bar_q80_hard002_recent_30d_daily_pnl.csv"
)
DEFAULT_OPENING_REGIME_SUMMARY_JSON = (
    ROOT_DIR
    / "data/research/tqqq_opening_regime_consistency_gates_v1"
    / "opening_regime_consistency_summary.json"
)
DEFAULT_OPENING_REGIME_SUMMARY_CSV = (
    ROOT_DIR
    / "data/research/tqqq_opening_regime_consistency_gates_v1"
    / "opening_regime_consistency_summary.csv"
)
DEFAULT_OPENING_REGIME_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_opening_regime_consistency_gates_v1"
    / "opening_regime_consistency_report.md"
)
DEFAULT_OPENING_REGIME_STRESS_SUMMARY_JSON = (
    ROOT_DIR
    / "data/research/tqqq_opening_regime_rth_no_squeeze_stress_v1"
    / "open_path_gate_manufacturing_stress_summary.json"
)
DEFAULT_OPENING_REGIME_STRESS_SUMMARY_CSV = (
    ROOT_DIR
    / "data/research/tqqq_opening_regime_rth_no_squeeze_stress_v1"
    / "open_path_gate_manufacturing_stress_summary.csv"
)
DEFAULT_OPENING_REGIME_STRESS_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_opening_regime_rth_no_squeeze_stress_v1"
    / "open_path_gate_manufacturing_stress_report.md"
)
DEFAULT_OPENING_REGIME_STABILITY_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_opening_regime_rth_no_squeeze_stability_v1"
    / "open_path_gate_stability_audit_summary.json"
)
DEFAULT_OPENING_REGIME_STABILITY_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_opening_regime_rth_no_squeeze_stability_v1"
    / "open_path_gate_stability_audit_report.md"
)
DEFAULT_PAPER_LOGGER = (
    ROOT_DIR / "data/research/tqqq_extended_path_blend_lowdd_paper_logger_v1/paper_logger_summary.json"
)
DEFAULT_LIVE_AUDIT = (
    ROOT_DIR / "data/research/tqqq_extended_path_blend_lowdd_live_fill_audit_v1/live_fill_audit_summary.json"
)
DEFAULT_DECISION_REPORT = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_blend_lowdd_limit_placement_fixedseed_patched_20260626_v1"
    / "limit_placement_report.md"
)
DEFAULT_CANDIDATE = "blend_ro1.00_vol0.75_eh0.00_midq0.35_hiq0.40_full1.00_mid0.35_low0.10"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build latest TQQQ low-DD + patient1c strategy package.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    parser.add_argument("--blend-summary", type=Path, default=DEFAULT_BLEND_SUMMARY)
    parser.add_argument("--placement-summary", type=Path, default=DEFAULT_PLACEMENT_SUMMARY)
    parser.add_argument("--selector-summary", type=Path, default=DEFAULT_SELECTOR_SUMMARY)
    parser.add_argument("--selected-orders", type=Path, default=DEFAULT_SELECTED_ORDERS)
    parser.add_argument("--gap-summary", type=Path, default=DEFAULT_GAP_SUMMARY)
    parser.add_argument("--session-summary", type=Path, default=DEFAULT_SESSION_SUMMARY)
    parser.add_argument("--feature-summary", type=Path, default=DEFAULT_FEATURE_SUMMARY)
    parser.add_argument("--extended-review-html", type=Path, default=DEFAULT_EXTENDED_REVIEW_HTML)
    parser.add_argument("--extended-recent-summary", type=Path, default=DEFAULT_EXTENDED_RECENT_SUMMARY)
    parser.add_argument("--patient-review-html", type=Path, default=DEFAULT_PATIENT_REVIEW_HTML)
    parser.add_argument("--patient-daily-pnl", type=Path, default=DEFAULT_PATIENT_DAILY_PNL)
    parser.add_argument("--original-review-html", type=Path, default=DEFAULT_ORIGINAL_REVIEW_HTML)
    parser.add_argument("--original-daily-pnl", type=Path, default=DEFAULT_ORIGINAL_DAILY_PNL)
    parser.add_argument("--extended-diagnostics-summary", type=Path, default=DEFAULT_EXTENDED_DIAGNOSTICS_SUMMARY)
    parser.add_argument("--extended-diagnostics-report", type=Path, default=DEFAULT_EXTENDED_DIAGNOSTICS_REPORT)
    parser.add_argument("--low-zero-summary", type=Path, default=DEFAULT_LOW_ZERO_SUMMARY)
    parser.add_argument("--low-zero-report", type=Path, default=DEFAULT_LOW_ZERO_REPORT)
    parser.add_argument("--low-zero-placement-summary", type=Path, default=DEFAULT_LOW_ZERO_PLACEMENT_SUMMARY)
    parser.add_argument("--low-zero-placement-report", type=Path, default=DEFAULT_LOW_ZERO_PLACEMENT_REPORT)
    parser.add_argument("--low-scale-calibration-summary-json", type=Path, default=DEFAULT_LOW_SCALE_CALIBRATION_SUMMARY_JSON)
    parser.add_argument("--low-scale-calibration-summary-csv", type=Path, default=DEFAULT_LOW_SCALE_CALIBRATION_SUMMARY_CSV)
    parser.add_argument("--low-scale-calibration-report", type=Path, default=DEFAULT_LOW_SCALE_CALIBRATION_REPORT)
    parser.add_argument("--low02-review-html", type=Path, default=DEFAULT_LOW02_REVIEW_HTML)
    parser.add_argument("--low02-review-csv", type=Path, default=DEFAULT_LOW02_REVIEW_CSV)
    parser.add_argument("--low02-daily-pnl", type=Path, default=DEFAULT_LOW02_DAILY_PNL)
    parser.add_argument("--low02-daily-pnl-csv", type=Path, default=DEFAULT_LOW02_DAILY_PNL_CSV)
    parser.add_argument("--open-path-gate-summary-json", type=Path, default=DEFAULT_OPEN_PATH_GATE_SUMMARY_JSON)
    parser.add_argument("--open-path-gate-summary-csv", type=Path, default=DEFAULT_OPEN_PATH_GATE_SUMMARY_CSV)
    parser.add_argument("--open-path-gate-report", type=Path, default=DEFAULT_OPEN_PATH_GATE_REPORT)
    parser.add_argument("--open-path-gate-review-html", type=Path, default=DEFAULT_OPEN_PATH_GATE_REVIEW_HTML)
    parser.add_argument("--open-path-gate-review-csv", type=Path, default=DEFAULT_OPEN_PATH_GATE_REVIEW_CSV)
    parser.add_argument("--open-path-gate-daily-pnl", type=Path, default=DEFAULT_OPEN_PATH_GATE_DAILY_PNL)
    parser.add_argument("--open-path-gate-daily-pnl-csv", type=Path, default=DEFAULT_OPEN_PATH_GATE_DAILY_PNL_CSV)
    parser.add_argument("--open-path-gate-stress-summary-json", type=Path, default=DEFAULT_OPEN_PATH_GATE_STRESS_SUMMARY_JSON)
    parser.add_argument("--open-path-gate-stress-summary-csv", type=Path, default=DEFAULT_OPEN_PATH_GATE_STRESS_SUMMARY_CSV)
    parser.add_argument("--open-path-gate-stress-report", type=Path, default=DEFAULT_OPEN_PATH_GATE_STRESS_REPORT)
    parser.add_argument("--open-path-gate-stability-summary", type=Path, default=DEFAULT_OPEN_PATH_GATE_STABILITY_SUMMARY)
    parser.add_argument("--open-path-gate-stability-report", type=Path, default=DEFAULT_OPEN_PATH_GATE_STABILITY_REPORT)
    parser.add_argument("--open-path-gate-stability-rank-summary", type=Path, default=DEFAULT_OPEN_PATH_GATE_STABILITY_RANK_SUMMARY)
    parser.add_argument("--open-path-gate-stability-rank-report", type=Path, default=DEFAULT_OPEN_PATH_GATE_STABILITY_RANK_REPORT)
    parser.add_argument("--opening-context-summary-json", type=Path, default=DEFAULT_OPENING_CONTEXT_SUMMARY_JSON)
    parser.add_argument("--opening-context-summary-csv", type=Path, default=DEFAULT_OPENING_CONTEXT_SUMMARY_CSV)
    parser.add_argument("--opening-context-report", type=Path, default=DEFAULT_OPENING_CONTEXT_REPORT)
    parser.add_argument("--opening-context-stress-summary-json", type=Path, default=DEFAULT_OPENING_CONTEXT_STRESS_SUMMARY_JSON)
    parser.add_argument("--opening-context-stress-summary-csv", type=Path, default=DEFAULT_OPENING_CONTEXT_STRESS_SUMMARY_CSV)
    parser.add_argument("--opening-context-stress-report", type=Path, default=DEFAULT_OPENING_CONTEXT_STRESS_REPORT)
    parser.add_argument("--opening-context-stability-summary", type=Path, default=DEFAULT_OPENING_CONTEXT_STABILITY_SUMMARY)
    parser.add_argument("--opening-context-stability-report", type=Path, default=DEFAULT_OPENING_CONTEXT_STABILITY_REPORT)
    parser.add_argument("--opening-qqq-bar-summary-json", type=Path, default=DEFAULT_OPENING_QQQ_BAR_SUMMARY_JSON)
    parser.add_argument("--opening-qqq-bar-summary-csv", type=Path, default=DEFAULT_OPENING_QQQ_BAR_SUMMARY_CSV)
    parser.add_argument("--opening-qqq-bar-report", type=Path, default=DEFAULT_OPENING_QQQ_BAR_REPORT)
    parser.add_argument("--opening-qqq-bar-stress-summary-json", type=Path, default=DEFAULT_OPENING_QQQ_BAR_STRESS_SUMMARY_JSON)
    parser.add_argument("--opening-qqq-bar-stress-summary-csv", type=Path, default=DEFAULT_OPENING_QQQ_BAR_STRESS_SUMMARY_CSV)
    parser.add_argument("--opening-qqq-bar-stress-report", type=Path, default=DEFAULT_OPENING_QQQ_BAR_STRESS_REPORT)
    parser.add_argument("--opening-qqq-bar-stability-summary", type=Path, default=DEFAULT_OPENING_QQQ_BAR_STABILITY_SUMMARY)
    parser.add_argument("--opening-qqq-bar-stability-report", type=Path, default=DEFAULT_OPENING_QQQ_BAR_STABILITY_REPORT)
    parser.add_argument("--opening-qqq-bar-review-html", type=Path, default=DEFAULT_OPENING_QQQ_BAR_REVIEW_HTML)
    parser.add_argument("--opening-qqq-bar-review-csv", type=Path, default=DEFAULT_OPENING_QQQ_BAR_REVIEW_CSV)
    parser.add_argument("--opening-qqq-bar-daily-pnl", type=Path, default=DEFAULT_OPENING_QQQ_BAR_DAILY_PNL)
    parser.add_argument("--opening-qqq-bar-daily-pnl-csv", type=Path, default=DEFAULT_OPENING_QQQ_BAR_DAILY_PNL_CSV)
    parser.add_argument("--opening-regime-summary-json", type=Path, default=DEFAULT_OPENING_REGIME_SUMMARY_JSON)
    parser.add_argument("--opening-regime-summary-csv", type=Path, default=DEFAULT_OPENING_REGIME_SUMMARY_CSV)
    parser.add_argument("--opening-regime-report", type=Path, default=DEFAULT_OPENING_REGIME_REPORT)
    parser.add_argument("--opening-regime-stress-summary-json", type=Path, default=DEFAULT_OPENING_REGIME_STRESS_SUMMARY_JSON)
    parser.add_argument("--opening-regime-stress-summary-csv", type=Path, default=DEFAULT_OPENING_REGIME_STRESS_SUMMARY_CSV)
    parser.add_argument("--opening-regime-stress-report", type=Path, default=DEFAULT_OPENING_REGIME_STRESS_REPORT)
    parser.add_argument("--opening-regime-stability-summary", type=Path, default=DEFAULT_OPENING_REGIME_STABILITY_SUMMARY)
    parser.add_argument("--opening-regime-stability-report", type=Path, default=DEFAULT_OPENING_REGIME_STABILITY_REPORT)
    parser.add_argument("--paper-logger", type=Path, default=DEFAULT_PAPER_LOGGER)
    parser.add_argument("--live-audit", type=Path, default=DEFAULT_LIVE_AUDIT)
    parser.add_argument("--decision-report", type=Path, default=DEFAULT_DECISION_REPORT)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    blend = pd.read_csv(args.blend_summary)
    candidate = one_row(blend[blend["name"] == args.candidate], args.candidate)
    placement = pd.read_csv(args.placement_summary)
    original_base = placement_row(placement, "original_limit", 1.0, 0.0)
    original_hard = placement_row(placement, "original_limit", 2.0, 3.0)
    patient_base = placement_row(placement, "original_patient_1c", 1.0, 0.0)
    patient_hard = placement_row(placement, "original_patient_1c", 2.0, 3.0)
    gap = read_json(args.gap_summary)
    selector = read_json(args.selector_summary)
    sessions = read_json(args.session_summary)
    features = read_json(args.feature_summary)
    paper_logger = read_json(args.paper_logger)
    live_audit = read_json(args.live_audit)
    extended_diagnostics = read_json(args.extended_diagnostics_summary)
    low_zero = read_json(args.low_zero_summary)
    low_zero_placement = pd.read_csv(args.low_zero_placement_summary)
    low_scale_calibration = read_json(args.low_scale_calibration_summary_json)
    open_path_gate = read_json(args.open_path_gate_summary_json)
    open_path_gate_stress = read_json(args.open_path_gate_stress_summary_json)
    open_path_gate_stability = read_json(args.open_path_gate_stability_summary)
    open_path_gate_stability_rank = read_json(args.open_path_gate_stability_rank_summary)
    opening_context = read_json(args.opening_context_summary_json)
    opening_context_stress = read_json(args.opening_context_stress_summary_json)
    opening_context_stability = read_json(args.opening_context_stability_summary)
    opening_qqq_bar = read_json(args.opening_qqq_bar_summary_json)
    opening_qqq_bar_stress = read_json(args.opening_qqq_bar_stress_summary_json)
    opening_qqq_bar_stability = read_json(args.opening_qqq_bar_stability_summary)
    opening_regime = read_json(args.opening_regime_summary_json)
    opening_regime_stress = read_json(args.opening_regime_stress_summary_json)
    opening_regime_stability = read_json(args.opening_regime_stability_summary)

    spec = build_spec(
        args,
        candidate=candidate,
        original_base=original_base,
        original_hard=original_hard,
        patient_base=patient_base,
        patient_hard=patient_hard,
        gap=gap,
        selector=selector,
        sessions=sessions,
        features=features,
        paper_logger=paper_logger,
        live_audit=live_audit,
        extended_diagnostics=extended_diagnostics,
        low_zero=low_zero,
        low_zero_placement=low_zero_placement,
        low_scale_calibration=low_scale_calibration,
        open_path_gate=open_path_gate,
        open_path_gate_stress=open_path_gate_stress,
        open_path_gate_stability=open_path_gate_stability,
        open_path_gate_stability_rank=open_path_gate_stability_rank,
        opening_context=opening_context,
        opening_context_stress=opening_context_stress,
        opening_context_stability=opening_context_stability,
        opening_qqq_bar=opening_qqq_bar,
        opening_qqq_bar_stress=opening_qqq_bar_stress,
        opening_qqq_bar_stability=opening_qqq_bar_stability,
        opening_regime=opening_regime,
        opening_regime_stress=opening_regime_stress,
        opening_regime_stability=opening_regime_stability,
    )
    gates = build_gates(spec)
    artifacts = build_artifacts(args, spec)

    spec_path = args.out_dir / "strategy_spec.json"
    gates_path = args.out_dir / "deployment_gates.csv"
    artifacts_path = args.out_dir / "artifact_manifest.csv"
    runbook_path = args.out_dir / "paper_trading_runbook.md"
    summary_path = args.out_dir / "strategy_package_summary.json"
    write_json(spec_path, spec)
    write_csv(gates_path, gates, ["gate", "status", "observed", "expected", "notes"])
    write_csv(artifacts_path, artifacts, ["artifact", "path", "role"])
    write_runbook(runbook_path, spec, gates)
    summary = {
        "strategy_id": spec["strategy_id"],
        "deployment_status": spec["deployment_status"],
        "generated_at": spec["generated_at"],
        "candidate": spec["candidate"]["name"],
        "paper_candidate": spec["paper_candidate"]["name"],
        "preferred_paper_execution": spec["execution"]["preferred_paper_policy"],
        "key_metrics": spec["metrics"],
        "outputs": {
            "strategy_spec": str(spec_path),
            "deployment_gates": str(gates_path),
            "artifact_manifest": str(artifacts_path),
            "paper_trading_runbook": str(runbook_path),
            "summary": str(summary_path),
        },
    }
    write_json(summary_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_spec(
    args: argparse.Namespace,
    *,
    candidate: dict[str, Any],
    original_base: dict[str, Any],
    original_hard: dict[str, Any],
    patient_base: dict[str, Any],
    patient_hard: dict[str, Any],
    gap: dict[str, Any],
    selector: dict[str, Any],
    sessions: dict[str, Any],
    features: dict[str, Any],
    paper_logger: dict[str, Any],
    live_audit: dict[str, Any],
    extended_diagnostics: dict[str, Any],
    low_zero: dict[str, Any],
    low_zero_placement: pd.DataFrame,
    low_scale_calibration: dict[str, Any],
    open_path_gate: dict[str, Any],
    open_path_gate_stress: dict[str, Any],
    open_path_gate_stability: dict[str, Any],
    open_path_gate_stability_rank: dict[str, Any],
    opening_context: dict[str, Any],
    opening_context_stress: dict[str, Any],
    opening_context_stability: dict[str, Any],
    opening_qqq_bar: dict[str, Any],
    opening_qqq_bar_stress: dict[str, Any],
    opening_qqq_bar_stability: dict[str, Any],
    opening_regime: dict[str, Any],
    opening_regime_stress: dict[str, Any],
    opening_regime_stability: dict[str, Any],
) -> dict[str, Any]:
    live_decision = live_audit.get("decision", {})
    open_path_gate_candidate = first_nonbaseline_gate(open_path_gate.get("top_rows", []))
    paper_metrics_source = open_path_gate_candidate if open_path_gate_candidate else candidate
    metrics = {
        "validation_trades": int(paper_metrics_source["validation_trades"]),
        "validation_win_rate": float(paper_metrics_source["validation_win_rate"]),
        "validation_total_net_pnl": float(paper_metrics_source["validation_total_net_pnl"]),
        "validation_max_drawdown": float(paper_metrics_source["validation_max_drawdown"]),
        "recent_trades": int(paper_metrics_source["recent_trades"]),
        "recent_win_rate": float(paper_metrics_source["recent_win_rate"]),
        "recent_total_net_pnl": float(paper_metrics_source["recent_total_net_pnl"]),
        "recent_max_drawdown": float(paper_metrics_source["recent_max_drawdown"]),
    }
    live_gate = {
        "min_live_orders": int(live_audit.get("min_live_orders", 20)),
        "min_live_touched_orders": int(live_audit.get("min_live_touched", 5)),
        "current_live_orders": int(live_decision.get("live_orders", 0)),
        "current_live_touched_orders": int(live_decision.get("live_touched_orders", 0)),
        "current_live_queue_miss_rate": float(live_decision.get("live_queue_miss_rate", 0.0)),
        "queue_miss_warning_threshold": float(live_decision.get("queue_miss_warning_threshold", 0.0)),
        "action": str(live_decision.get("action", "collect_live_fills_before_policy_change")),
    }
    patched_symbols = {
        row["symbol"]: {
            "patched_end_time": row["patched_end_time"],
            "polygon_end_time": row["polygon_end_time"],
            "yfinance_added_rows": int(row["yfinance_added_rows"]),
            "zero_volume_rows_added": int(row["yfinance_zero_volume_rows_added"]),
            "output_path": row["output_path"],
        }
        for row in gap.get("symbols", [])
    }
    live_sample_ready = (
        live_gate["current_live_orders"] >= live_gate["min_live_orders"]
        and live_gate["current_live_touched_orders"] >= live_gate["min_live_touched_orders"]
    )
    selected_orders_max_session = max_session_date(args.selected_orders)
    selector_last_session = str(selector.get("last_session", ""))
    features_last_session = str(features.get("last_session", ""))
    deployment_status = "paper_ready_live_fill_sample_required"
    if live_sample_ready and live_gate["current_live_queue_miss_rate"] <= live_gate["queue_miss_warning_threshold"]:
        deployment_status = "paper_ready_execution_ok"
    if live_sample_ready and live_gate["current_live_queue_miss_rate"] > live_gate["queue_miss_warning_threshold"]:
        deployment_status = "paper_ready_use_patient1c_defense"
    return {
        "strategy_id": "tqqq_lowdd_blend_patient1c_v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "deployment_status": deployment_status,
        "candidate": {
            "name": args.candidate,
            "score": "risk_on + 0.75 * premarket_volatility, fold-train normalized",
            "full_scale": float(candidate["full_scale"]),
            "mid_scale": float(candidate["mid_scale"]),
            "low_scale": float(candidate["low_scale"]),
            "mid_quantile": float(candidate["mid_quantile"]),
            "high_quantile": float(candidate["high_quantile"]),
            "orders": int(candidate["orders"]),
            "avg_position_scale": float(candidate["avg_position_scale"]),
        },
        "paper_candidate": {
            "name": str(open_path_gate_candidate.get("gate_name", "baseline_low02_no_extra_gate")),
            "base_candidate": args.candidate,
            "preferred_execution": "original_patient_1c",
            "base_low_scale": float(open_path_gate.get("base_low_scale", 0.02)),
            "fail_scale": float(open_path_gate_candidate.get("fail_scale", 0.02)),
            "feature": str(open_path_gate_candidate.get("feature", "")),
            "direction": str(open_path_gate_candidate.get("direction", "")),
            "quantile": open_path_gate_candidate.get("quantile", ""),
            "downscaled_orders": int(open_path_gate_candidate.get("downscaled_orders", 0)),
            "downscaled_order_pct": float(open_path_gate_candidate.get("downscaled_order_pct", 0.0)),
            "metrics_source": "extended_open_path_sizing_gate.paper_candidate",
            "metrics": metrics,
            "status": "paper_ready_live_fill_sample_required",
        },
        "data": {
            "status": "research_only_patched_through_2026_06_26",
            "polygon_primary_end": patched_symbols.get("TQQQ", {}).get("polygon_end_time", ""),
            "patched_end": patched_symbols.get("TQQQ", {}).get("patched_end_time", ""),
            "symbols": patched_symbols,
            "risk_note": "yfinance extended-hours rows can have zero volume; use patched data for research visibility, not production liquidity assumptions.",
        },
        "features": {
            "extended_session_klines": sessions.get("klines", ""),
            "extended_path_features": features.get("features", ""),
            "session_first": features.get("first_session", ""),
            "session_last": features.get("last_session", ""),
            "sessions": int(features.get("sessions", 0)),
            "no_future_audit": {
                **features.get("audit", {}),
                **sessions.get("leak_safety", {}),
            },
        },
        "reviews": {
            "extended_session_recent_30d_html": str(args.extended_review_html),
            "extended_session_recent_30d_summary": str(args.extended_recent_summary),
            "patient1c_hard_recent_30d_trade_review": str(args.patient_review_html),
            "patient1c_hard_recent_30d_daily_pnl": str(args.patient_daily_pnl),
            "original_limit_recent_30d_trade_review": str(args.original_review_html),
            "original_limit_recent_30d_daily_pnl": str(args.original_daily_pnl),
            "low02_patient1c_hard_recent_30d_trade_review": str(args.low02_review_html),
            "low02_patient1c_hard_recent_30d_trade_review_summary": str(args.low02_review_csv),
            "low02_patient1c_hard_recent_30d_daily_pnl": str(args.low02_daily_pnl),
            "low02_patient1c_hard_recent_30d_daily_pnl_summary": str(args.low02_daily_pnl_csv),
            "uvxy_pre60_closepos_gate_recent_30d_trade_review": str(args.open_path_gate_review_html),
            "uvxy_pre60_closepos_gate_recent_30d_trade_review_summary": str(args.open_path_gate_review_csv),
            "uvxy_pre60_closepos_gate_recent_30d_daily_pnl": str(args.open_path_gate_daily_pnl),
            "uvxy_pre60_closepos_gate_recent_30d_daily_pnl_summary": str(args.open_path_gate_daily_pnl_csv),
        },
        "extended_time_diagnostics": {
            "summary": str(args.extended_diagnostics_summary),
            "report": str(args.extended_diagnostics_report),
            "audit": extended_diagnostics.get("audit", {}),
            "key_tier_rows": extended_diagnostics.get("key_tier_rows", []),
            "stress_trade_tier_rows": extended_diagnostics.get("stress_trade_tier_rows", []),
            "interpretation": "Extended-time path score is useful mainly as payoff-quality sizing; low tier fills more easily but loses money under hard stress.",
        },
        "defensive_modes": {
            "low_tier_zero": {
                "summary": str(args.low_zero_summary),
                "report": str(args.low_zero_report),
                "hard_stress_summary": str(args.low_zero_placement_summary),
                "hard_stress_report": str(args.low_zero_placement_report),
                "audit": low_zero.get("audit", {}),
                "rows": low_zero.get("rows", []),
                "hard_stress_key_rows": placement_key_rows(low_zero_placement),
                "interpretation": "Low-tier zero improves per-trade quality but currently has fewer than 50 validation fills, so keep it as a defensive/paper override instead of the primary profile.",
            }
        },
        "low_tier_scale_calibration": {
            "summary_json": str(args.low_scale_calibration_summary_json),
            "summary_csv": str(args.low_scale_calibration_summary_csv),
            "report": str(args.low_scale_calibration_report),
            "audit": low_scale_calibration.get("audit", {}),
            "preferred_patient1c_hard_stress_rows": compact_low_scale_rows(
                low_scale_calibration.get("preferred_patient1c_hard_stress_rows", [])
            ),
            "paper_candidate": {
                "low_scale": 0.02,
                "execution_policy": "original_patient_1c",
                "fill_through_cents": 2.0,
                "exit_adverse_cents": 3.0,
                "status": "paper_candidate_live_quantity_and_fill_evidence_required",
                "review_html": str(args.low02_review_html),
                "daily_pnl": str(args.low02_daily_pnl),
                "interpretation": "Low=0.02 keeps the validation trade-count gate while reducing low-tier loss exposure; treat it as a paper candidate because tiny low-tier orders can be altered by share rounding and live queue behavior.",
            },
        },
        "extended_open_path_sizing_gate": {
            "summary_json": str(args.open_path_gate_summary_json),
            "summary_csv": str(args.open_path_gate_summary_csv),
            "report": str(args.open_path_gate_report),
            "audit": open_path_gate.get("audit", {}),
            "baseline": compact_gate_row(open_path_gate.get("baseline", {})),
            "paper_candidate": compact_gate_row(open_path_gate_candidate),
            "paper_candidate_status": "research_candidate_live_quantity_and_fill_evidence_required",
            "review_html": str(args.open_path_gate_review_html),
            "daily_pnl": str(args.open_path_gate_daily_pnl),
            "manufacturing_stress": {
                "summary_json": str(args.open_path_gate_stress_summary_json),
                "summary_csv": str(args.open_path_gate_stress_summary_csv),
                "report": str(args.open_path_gate_stress_report),
                "audit": open_path_gate_stress.get("audit", {}),
                "key_rows": compact_stress_rows(open_path_gate_stress.get("key_rows", [])),
                "interpretation": (
                    "The gate improves loss distribution through the 1c/2c trade-through cases, "
                    "but 3c/5c trade-through requirements make both baseline and gate fail the validation trade-count/win gates."
                ),
            },
            "stability_audit": {
                "summary_json": str(args.open_path_gate_stability_summary),
                "report": str(args.open_path_gate_stability_report),
                "matched_trades": int(open_path_gate_stability.get("matched_trades", 0)),
                "downscaled_matched_trades": int(open_path_gate_stability.get("downscaled_matched_trades", 0)),
                "validation_net_delta": float(open_path_gate_stability.get("validation_net_delta", 0.0)),
                "recent_net_delta": float(open_path_gate_stability.get("recent_net_delta", 0.0)),
                "positive_months": int(open_path_gate_stability.get("positive_months", 0)),
                "negative_months": int(open_path_gate_stability.get("negative_months", 0)),
                "top_positive_share_of_total_delta": float(
                    open_path_gate_stability.get("top_positive_share_of_total_delta", 0.0)
                ),
                "largest_negative_delta": float(open_path_gate_stability.get("largest_negative_delta", 0.0)),
                "interpretation": (
                    "The UVXY gate remains the best saved candidate, but improvement is concentrated in a few avoided losers; "
                    "paper sampling must track whether downscaled winners are being systematically underpaid."
                ),
            },
            "stability_rank": {
                "summary_json": str(args.open_path_gate_stability_rank_summary),
                "report": str(args.open_path_gate_stability_rank_report),
                "gates_ranked": int(open_path_gate_stability_rank.get("gates_ranked", 0)),
                "top_rows": compact_stability_rank_rows(open_path_gate_stability_rank.get("top_rows", [])),
            },
            "interpretation": (
                "Use extended/open path data as a sizing brake: keep the low=0.02 baseline, "
                "and downscale unfavorable UVXY pre60 close-position regimes to 0.02 instead of deleting orders."
            ),
        },
        "opening_context_followup": {
            "summary_json": str(args.opening_context_summary_json),
            "summary_csv": str(args.opening_context_summary_csv),
            "report": str(args.opening_context_report),
            "audit": opening_context.get("audit", {}),
            "best_research_row": compact_gate_row(first_nonbaseline_gate(opening_context.get("top_rows", []))),
            "manufacturing_stress": {
                "summary_json": str(args.opening_context_stress_summary_json),
                "summary_csv": str(args.opening_context_stress_summary_csv),
                "report": str(args.opening_context_stress_report),
                "audit": opening_context_stress.get("audit", {}),
                "key_rows": compact_stress_rows(opening_context_stress.get("key_rows", [])),
            },
            "stability_audit": {
                "summary_json": str(args.opening_context_stability_summary),
                "report": str(args.opening_context_stability_report),
                "matched_trades": int(opening_context_stability.get("matched_trades", 0)),
                "downscaled_matched_trades": int(opening_context_stability.get("downscaled_matched_trades", 0)),
                "validation_net_delta": float(opening_context_stability.get("validation_net_delta", 0.0)),
                "recent_net_delta": float(opening_context_stability.get("recent_net_delta", 0.0)),
                "positive_delta_trades": int(opening_context_stability.get("positive_delta_trades", 0)),
                "negative_delta_trades": int(opening_context_stability.get("negative_delta_trades", 0)),
                "largest_positive_delta": float(opening_context_stability.get("largest_positive_delta", 0.0)),
                "largest_negative_delta": float(opening_context_stability.get("largest_negative_delta", 0.0)),
                "positive_months": int(opening_context_stability.get("positive_months", 0)),
                "negative_months": int(opening_context_stability.get("negative_months", 0)),
            },
            "status": "not_promoted",
            "interpretation": (
                "Signal-time opening context can reduce drawdown by shrinking size, but the tested best row reduced "
                "validation/recent net PnL and concentrated the delta in the 2026-06-25 cluster. Keep current UVXY "
                "pre60 gate as the paper candidate; treat opening context as risk-control research only."
            ),
            "qqq_bar_watchlist_candidate": {
                "summary_json": str(args.opening_qqq_bar_summary_json),
                "summary_csv": str(args.opening_qqq_bar_summary_csv),
                "report": str(args.opening_qqq_bar_report),
                "research_row": compact_gate_row(first_nonbaseline_gate(opening_qqq_bar.get("top_rows", []))),
                "manufacturing_stress": {
                    "summary_json": str(args.opening_qqq_bar_stress_summary_json),
                    "summary_csv": str(args.opening_qqq_bar_stress_summary_csv),
                    "report": str(args.opening_qqq_bar_stress_report),
                    "key_rows": compact_stress_rows(opening_qqq_bar_stress.get("key_rows", [])),
                },
                "stability_audit": {
                    "summary_json": str(args.opening_qqq_bar_stability_summary),
                    "report": str(args.opening_qqq_bar_stability_report),
                    "matched_trades": int(opening_qqq_bar_stability.get("matched_trades", 0)),
                    "downscaled_matched_trades": int(opening_qqq_bar_stability.get("downscaled_matched_trades", 0)),
                    "validation_net_delta": float(opening_qqq_bar_stability.get("validation_net_delta", 0.0)),
                    "recent_net_delta": float(opening_qqq_bar_stability.get("recent_net_delta", 0.0)),
                    "positive_delta_trades": int(opening_qqq_bar_stability.get("positive_delta_trades", 0)),
                    "negative_delta_trades": int(opening_qqq_bar_stability.get("negative_delta_trades", 0)),
                    "largest_positive_delta": float(opening_qqq_bar_stability.get("largest_positive_delta", 0.0)),
                    "largest_negative_delta": float(opening_qqq_bar_stability.get("largest_negative_delta", 0.0)),
                    "positive_months": int(opening_qqq_bar_stability.get("positive_months", 0)),
                    "negative_months": int(opening_qqq_bar_stability.get("negative_months", 0)),
                    "top_positive_share_of_total_delta": float(
                        opening_qqq_bar_stability.get("top_positive_share_of_total_delta", 0.0)
                    ),
                },
                "review_html": str(args.opening_qqq_bar_review_html),
                "review_csv": str(args.opening_qqq_bar_review_csv),
                "daily_pnl": str(args.opening_qqq_bar_daily_pnl),
                "daily_pnl_csv": str(args.opening_qqq_bar_daily_pnl_csv),
                "status": "watchlist_not_promoted",
                "interpretation": (
                    "This QQQ 1m bar-return brake improves the primary 2c hard scenario and recent 30d PnL, "
                    "but loses to the current UVXY gate under the easier 1c fill-through case and its net edge is "
                    "concentrated in a small number of trades. Keep it on the paper watchlist, not as the active paper candidate."
                ),
            },
            "low_degree_regime_followup": {
                "summary_json": str(args.opening_regime_summary_json),
                "summary_csv": str(args.opening_regime_summary_csv),
                "report": str(args.opening_regime_report),
                "audit": opening_regime.get("audit", {}),
                "best_research_row": compact_regime_row(
                    first_named_nonbaseline(
                        opening_regime.get("top_rows", []),
                        {"current_uvxy_pre60_gate_no_extra_regime"},
                    )
                ),
                "manufacturing_stress": {
                    "summary_json": str(args.opening_regime_stress_summary_json),
                    "summary_csv": str(args.opening_regime_stress_summary_csv),
                    "report": str(args.opening_regime_stress_report),
                    "key_rows": compact_stress_rows(opening_regime_stress.get("key_rows", [])),
                },
                "stability_audit": {
                    "summary_json": str(args.opening_regime_stability_summary),
                    "report": str(args.opening_regime_stability_report),
                    "matched_trades": int(opening_regime_stability.get("matched_trades", 0)),
                    "downscaled_matched_trades": int(opening_regime_stability.get("downscaled_matched_trades", 0)),
                    "validation_net_delta": float(opening_regime_stability.get("validation_net_delta", 0.0)),
                    "recent_net_delta": float(opening_regime_stability.get("recent_net_delta", 0.0)),
                    "positive_delta_trades": int(opening_regime_stability.get("positive_delta_trades", 0)),
                    "negative_delta_trades": int(opening_regime_stability.get("negative_delta_trades", 0)),
                    "largest_positive_delta": float(opening_regime_stability.get("largest_positive_delta", 0.0)),
                    "largest_negative_delta": float(opening_regime_stability.get("largest_negative_delta", 0.0)),
                    "positive_months": int(opening_regime_stability.get("positive_months", 0)),
                    "negative_months": int(opening_regime_stability.get("negative_months", 0)),
                },
                "status": "not_promoted",
                "interpretation": (
                    "The hand-built low-degree opening regimes did not improve the current UVXY gate. The closest row "
                    "improved recent 30d PnL but lost validation PnL across the 1c/2c main stress cases, with only minor "
                    "drawdown improvement. Treat this as a negative result and avoid adding another opening regime layer."
                ),
            },
        },
        "metrics": metrics,
        "execution": {
            "research_baseline_policy": "original_limit",
            "preferred_paper_policy": "original_patient_1c",
            "original_limit_base": execution_metrics(original_base),
            "original_limit_hard_stress": execution_metrics(original_hard),
            "patient1c_base": execution_metrics(patient_base),
            "patient1c_hard_stress": execution_metrics(patient_hard),
            "paper_logger": paper_logger.get("outputs", {}),
            "live_fill_gate": live_gate,
        },
        "known_limits": {
            "selector_last_session": selector_last_session,
            "patched_data_last_session": features_last_session,
            "selected_strategy_orders_max_session": selected_orders_max_session,
            "selected_strategy_has_2026_06_26_order": selected_orders_max_session >= "2026-06-26",
            "needs_upstream_selector_refresh_for_2026_06_26_orders": selector_last_session != features_last_session,
            "production_promotion_blocker": "live touched-vs-filled sample is empty",
            "selection_note": "Patched raw orders and selector folds cover 2026-06-26; the chosen strategy has no selected order after 2026-06-25.",
        },
        "artifacts": {
            "blend_summary": str(args.blend_summary),
            "placement_summary": str(args.placement_summary),
            "selector_summary": str(args.selector_summary),
            "selected_orders": str(args.selected_orders),
            "gap_summary": str(args.gap_summary),
            "session_summary": str(args.session_summary),
            "feature_summary": str(args.feature_summary),
            "extended_diagnostics_summary": str(args.extended_diagnostics_summary),
            "extended_diagnostics_report": str(args.extended_diagnostics_report),
            "low_zero_summary": str(args.low_zero_summary),
            "low_zero_report": str(args.low_zero_report),
            "low_zero_placement_summary": str(args.low_zero_placement_summary),
            "low_zero_placement_report": str(args.low_zero_placement_report),
            "low_scale_calibration_summary_json": str(args.low_scale_calibration_summary_json),
            "low_scale_calibration_summary_csv": str(args.low_scale_calibration_summary_csv),
            "low_scale_calibration_report": str(args.low_scale_calibration_report),
            "low02_review_html": str(args.low02_review_html),
            "low02_review_csv": str(args.low02_review_csv),
            "low02_daily_pnl": str(args.low02_daily_pnl),
            "low02_daily_pnl_csv": str(args.low02_daily_pnl_csv),
            "open_path_gate_summary_json": str(args.open_path_gate_summary_json),
            "open_path_gate_summary_csv": str(args.open_path_gate_summary_csv),
            "open_path_gate_report": str(args.open_path_gate_report),
            "open_path_gate_review_html": str(args.open_path_gate_review_html),
            "open_path_gate_review_csv": str(args.open_path_gate_review_csv),
            "open_path_gate_daily_pnl": str(args.open_path_gate_daily_pnl),
            "open_path_gate_daily_pnl_csv": str(args.open_path_gate_daily_pnl_csv),
            "open_path_gate_stress_summary_json": str(args.open_path_gate_stress_summary_json),
            "open_path_gate_stress_summary_csv": str(args.open_path_gate_stress_summary_csv),
            "open_path_gate_stress_report": str(args.open_path_gate_stress_report),
            "open_path_gate_stability_summary": str(args.open_path_gate_stability_summary),
            "open_path_gate_stability_report": str(args.open_path_gate_stability_report),
            "open_path_gate_stability_rank_summary": str(args.open_path_gate_stability_rank_summary),
            "open_path_gate_stability_rank_report": str(args.open_path_gate_stability_rank_report),
            "opening_context_summary_json": str(args.opening_context_summary_json),
            "opening_context_summary_csv": str(args.opening_context_summary_csv),
            "opening_context_report": str(args.opening_context_report),
            "opening_context_stress_summary_json": str(args.opening_context_stress_summary_json),
            "opening_context_stress_summary_csv": str(args.opening_context_stress_summary_csv),
            "opening_context_stress_report": str(args.opening_context_stress_report),
            "opening_context_stability_summary": str(args.opening_context_stability_summary),
            "opening_context_stability_report": str(args.opening_context_stability_report),
            "opening_qqq_bar_summary_json": str(args.opening_qqq_bar_summary_json),
            "opening_qqq_bar_summary_csv": str(args.opening_qqq_bar_summary_csv),
            "opening_qqq_bar_report": str(args.opening_qqq_bar_report),
            "opening_qqq_bar_stress_summary_json": str(args.opening_qqq_bar_stress_summary_json),
            "opening_qqq_bar_stress_summary_csv": str(args.opening_qqq_bar_stress_summary_csv),
            "opening_qqq_bar_stress_report": str(args.opening_qqq_bar_stress_report),
            "opening_qqq_bar_stability_summary": str(args.opening_qqq_bar_stability_summary),
            "opening_qqq_bar_stability_report": str(args.opening_qqq_bar_stability_report),
            "opening_qqq_bar_review_html": str(args.opening_qqq_bar_review_html),
            "opening_qqq_bar_review_csv": str(args.opening_qqq_bar_review_csv),
            "opening_qqq_bar_daily_pnl": str(args.opening_qqq_bar_daily_pnl),
            "opening_qqq_bar_daily_pnl_csv": str(args.opening_qqq_bar_daily_pnl_csv),
            "opening_regime_summary_json": str(args.opening_regime_summary_json),
            "opening_regime_summary_csv": str(args.opening_regime_summary_csv),
            "opening_regime_report": str(args.opening_regime_report),
            "opening_regime_stress_summary_json": str(args.opening_regime_stress_summary_json),
            "opening_regime_stress_summary_csv": str(args.opening_regime_stress_summary_csv),
            "opening_regime_stress_report": str(args.opening_regime_stress_report),
            "opening_regime_stability_summary": str(args.opening_regime_stability_summary),
            "opening_regime_stability_report": str(args.opening_regime_stability_report),
            "paper_logger": str(args.paper_logger),
            "live_audit": str(args.live_audit),
            "decision_report": str(args.decision_report),
        },
    }


def execution_metrics(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "validation_trades": int(row["validation_trades"]),
        "validation_win_rate": float(row["validation_win_rate"]),
        "validation_total_net_pnl": float(row["validation_total_net_pnl"]),
        "validation_max_drawdown": float(row["validation_max_drawdown"]),
        "recent_trades": int(row["recent_trades"]),
        "recent_win_rate": float(row["recent_win_rate"]),
        "recent_total_net_pnl": float(row["recent_total_net_pnl"]),
        "manufacturing_pass": bool(row["manufacturing_pass"]),
    }


def placement_key_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    keys = (
        ("original_limit", 1.0, 0.0),
        ("original_limit", 2.0, 3.0),
        ("original_patient_1c", 2.0, 3.0),
        ("original_patient_1c", 1.0, 3.0),
    )
    rows: list[dict[str, Any]] = []
    for policy, fill, exit_adv in keys:
        found = frame[
            (frame["policy"].astype(str) == policy)
            & (pd.to_numeric(frame["fill_through_cents"], errors="coerce") == fill)
            & (pd.to_numeric(frame["exit_adverse_cents"], errors="coerce") == exit_adv)
        ]
        if found.empty:
            continue
        item = found.iloc[0].to_dict()
        rows.append(
            {
                "policy": policy,
                "fill_through_cents": fill,
                "exit_adverse_cents": exit_adv,
                "manufacturing_pass": bool(item.get("manufacturing_pass", False)),
                "validation_trades": int(item.get("validation_trades", 0)),
                "validation_win_rate": float(item.get("validation_win_rate", 0.0)),
                "validation_total_net_pnl": float(item.get("validation_total_net_pnl", 0.0)),
                "validation_max_drawdown": float(item.get("validation_max_drawdown", 0.0)),
                "recent_trades": int(item.get("recent_trades", 0)),
                "recent_win_rate": float(item.get("recent_win_rate", 0.0)),
                "recent_total_net_pnl": float(item.get("recent_total_net_pnl", 0.0)),
            }
        )
    return rows


def compact_low_scale_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for row in rows:
        compact.append(
            {
                "low_scale": float(row.get("low_scale", 0.0)),
                "zero_size_orders": int(row.get("zero_size_orders", 0)),
                "tiny_size_orders": int(row.get("tiny_size_orders", 0)),
                "avg_position_scale": float(row.get("avg_position_scale", 0.0)),
                "validation_trades": int(row.get("validation_trades", 0)),
                "validation_win_rate": float(row.get("validation_win_rate", 0.0)),
                "validation_total_net_pnl": float(row.get("validation_total_net_pnl", 0.0)),
                "validation_max_drawdown": float(row.get("validation_max_drawdown", 0.0)),
                "recent_trades": int(row.get("recent_trades", 0)),
                "recent_win_rate": float(row.get("recent_win_rate", 0.0)),
                "recent_total_net_pnl": float(row.get("recent_total_net_pnl", 0.0)),
                "manufacturing_pass": bool(row.get("manufacturing_pass", False)),
            }
        )
    return sorted(compact, key=lambda item: item["low_scale"])


def first_nonbaseline_gate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        if str(row.get("gate_name", "")) != "baseline_low02_no_extra_gate":
            return row
    return {}


def first_named_nonbaseline(rows: list[dict[str, Any]], baseline_names: set[str]) -> dict[str, Any]:
    for row in rows:
        if str(row.get("gate_name", "")) not in baseline_names:
            return row
    return {}


def compact_gate_row(row: dict[str, Any]) -> dict[str, Any]:
    if not row:
        return {}
    return {
        "gate_name": str(row.get("gate_name", "")),
        "feature": str(row.get("feature", "")),
        "direction": str(row.get("direction", "")),
        "quantile": row.get("quantile", ""),
        "downscaled_orders": int(row.get("downscaled_orders", 0)),
        "avg_position_scale_after": float(row.get("avg_position_scale_after", 0.0)),
        "validation_trades": int(row.get("validation_trades", 0)),
        "validation_win_rate": float(row.get("validation_win_rate", 0.0)),
        "validation_total_net_pnl": float(row.get("validation_total_net_pnl", 0.0)),
        "validation_max_drawdown": float(row.get("validation_max_drawdown", 0.0)),
        "recent_trades": int(row.get("recent_trades", 0)),
        "recent_win_rate": float(row.get("recent_win_rate", 0.0)),
        "recent_total_net_pnl": float(row.get("recent_total_net_pnl", 0.0)),
        "recent_max_drawdown": float(row.get("recent_max_drawdown", 0.0)),
        "manufacturing_pass": bool(row.get("manufacturing_pass", False)),
    }


def compact_regime_row(row: dict[str, Any]) -> dict[str, Any]:
    if not row:
        return {}
    return {
        "gate_name": str(row.get("gate_name", "")),
        "regime": str(row.get("regime", "")),
        "conditions": str(row.get("conditions", "")),
        "min_pass": row.get("min_pass", ""),
        "fail_scale": float(row.get("fail_scale", 0.0)),
        "downscaled_orders": int(row.get("downscaled_orders", 0)),
        "newly_downscaled_orders": int(row.get("newly_downscaled_orders", 0)),
        "avg_position_scale_after": float(row.get("avg_position_scale_after", 0.0)),
        "validation_trades": int(row.get("validation_trades", 0)),
        "validation_win_rate": float(row.get("validation_win_rate", 0.0)),
        "validation_total_net_pnl": float(row.get("validation_total_net_pnl", 0.0)),
        "validation_max_drawdown": float(row.get("validation_max_drawdown", 0.0)),
        "recent_trades": int(row.get("recent_trades", 0)),
        "recent_win_rate": float(row.get("recent_win_rate", 0.0)),
        "recent_total_net_pnl": float(row.get("recent_total_net_pnl", 0.0)),
        "recent_max_drawdown": float(row.get("recent_max_drawdown", 0.0)),
        "manufacturing_pass": bool(row.get("manufacturing_pass", False)),
    }


def compact_stress_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for row in rows:
        compact.append(
            {
                "variant": str(row.get("variant", "")),
                "scenario_key": str(row.get("scenario_key", "")),
                "fill_through_cents": float(row.get("fill_through_cents", 0.0)),
                "entry_participation_pct": float(row.get("entry_participation_pct", 0.0)),
                "min_fill_fraction": float(row.get("min_fill_fraction", 0.0)),
                "exit_adverse_cents": float(row.get("exit_adverse_cents", 0.0)),
                "filled_orders": int(row.get("filled_orders", 0)),
                "missed_no_touch_orders": int(row.get("missed_no_touch_orders", 0)),
                "validation_trades": int(row.get("validation_trades", 0)),
                "validation_win_rate": float(row.get("validation_win_rate", 0.0)),
                "validation_total_net_pnl": float(row.get("validation_total_net_pnl", 0.0)),
                "validation_max_drawdown": float(row.get("validation_max_drawdown", 0.0)),
                "recent_trades": int(row.get("recent_trades", 0)),
                "recent_total_net_pnl": float(row.get("recent_total_net_pnl", 0.0)),
                "manufacturing_pass": bool(row.get("manufacturing_pass", False)),
            }
        )
    return compact


def compact_stability_rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for row in rows[:10]:
        compact.append(
            {
                "gate_name": str(row.get("gate_name", "")),
                "validation_delta": float(row.get("validation_delta", 0.0)),
                "recent_delta": float(row.get("recent_delta", 0.0)),
                "positive_months": int(row.get("positive_months", 0)),
                "negative_months": int(row.get("negative_months", 0)),
                "positive_folds": int(row.get("positive_folds", 0)),
                "negative_folds": int(row.get("negative_folds", 0)),
                "top3_positive_share_of_total_delta": float(row.get("top3_positive_share_of_total_delta", 0.0)),
                "largest_negative_delta": float(row.get("largest_negative_delta", 0.0)),
                "stable_score": float(row.get("stable_score", 0.0)),
            }
        )
    return compact


def build_gates(spec: dict[str, Any]) -> list[dict[str, Any]]:
    metrics = spec["metrics"]
    patient_hard = spec["execution"]["patient1c_hard_stress"]
    live = spec["execution"]["live_fill_gate"]
    low02 = next(
        (
            row
            for row in spec["low_tier_scale_calibration"]["preferred_patient1c_hard_stress_rows"]
            if abs(float(row["low_scale"]) - 0.02) < 1e-9
        ),
        {},
    )
    open_path_gate = spec["extended_open_path_sizing_gate"]["paper_candidate"]
    return [
        gate("validation_min_trades", metrics["validation_trades"] >= 50, metrics["validation_trades"], ">= 50", ""),
        gate("validation_win_rate", metrics["validation_win_rate"] >= 0.60, metrics["validation_win_rate"], ">= 0.60", ""),
        gate("validation_net_positive", metrics["validation_total_net_pnl"] > 0, metrics["validation_total_net_pnl"], "> 0", ""),
        gate(
            "patient1c_2c3c_stress_pass",
            bool(patient_hard["manufacturing_pass"]),
            patient_hard["validation_win_rate"],
            "pass and win >= 0.60",
            "narrow pass at 60.0%",
        ),
        gate(
            "patched_features_cover_2026_06_26",
            spec["features"]["session_last"] == "2026-06-26",
            spec["features"]["session_last"],
            "2026-06-26",
            "research-only yfinance gap patch",
        ),
        gate(
            "low02_patient1c_2c3c_stress_pass",
            bool(low02.get("manufacturing_pass", False)),
            low02.get("validation_win_rate", ""),
            "pass and win >= 0.60",
            "paper candidate; verify tiny-order quantity and live fills before promotion",
        ),
        gate(
            "uvxy_pre60_closepos_sizing_gate_pass",
            bool(open_path_gate.get("manufacturing_pass", False)),
            open_path_gate.get("validation_total_net_pnl", ""),
            "pass under patient1c 2c3c hard stress",
            "research candidate; thresholds are causal but selection still needs paper/live confirmation",
        ),
        gate(
            "upstream_orders_cover_patched_last_session",
            not spec["known_limits"]["needs_upstream_selector_refresh_for_2026_06_26_orders"],
            spec["known_limits"]["selector_last_session"],
            spec["features"]["session_last"],
            "fixedseed selector folds rebuilt on patched data",
        ),
        gate(
            "selected_strategy_order_max_session",
            True,
            spec["known_limits"]["selected_strategy_orders_max_session"],
            "not a pass/fail gate",
            spec["known_limits"]["selection_note"],
        ),
        gate("live_orders_minimum", live["current_live_orders"] >= live["min_live_orders"], live["current_live_orders"], f">= {live['min_live_orders']}", ""),
        gate(
            "live_touched_orders_minimum",
            live["current_live_touched_orders"] >= live["min_live_touched_orders"],
            live["current_live_touched_orders"],
            f">= {live['min_live_touched_orders']}",
            "",
        ),
        gate(
            "live_queue_miss_ok",
            live["current_live_orders"] >= live["min_live_orders"]
            and live["current_live_touched_orders"] >= live["min_live_touched_orders"]
            and live["current_live_queue_miss_rate"] <= live["queue_miss_warning_threshold"],
            live["current_live_queue_miss_rate"],
            f"<= {live['queue_miss_warning_threshold']:.6f}",
            "requires live sample first",
        ),
    ]


def gate(name: str, passed: bool, observed: Any, expected: str, notes: str) -> dict[str, Any]:
    return {
        "gate": name,
        "status": "pass" if passed else "pending",
        "observed": observed,
        "expected": expected,
        "notes": notes,
    }


def build_artifacts(args: argparse.Namespace, spec: dict[str, Any]) -> list[dict[str, str]]:
    rows = [
        ("blend_summary", str(args.blend_summary), "candidate sizing metrics"),
        ("placement_summary", str(args.placement_summary), "execution placement stress"),
        ("selector_summary", str(args.selector_summary), "fixedseed selector fold audit summary"),
        ("selected_orders", str(args.selected_orders), "selected strategy order file"),
        ("gap_summary", str(args.gap_summary), "data patch manifest"),
        ("session_summary", str(args.session_summary), "patched extended-session k-lines"),
        ("feature_summary", str(args.feature_summary), "patched extended path features"),
        ("extended_session_recent_30d_review", str(args.extended_review_html), "recent extended-session k-line review"),
        ("extended_session_recent_30d_summary", str(args.extended_recent_summary), "recent extended-session coverage table"),
        ("patient1c_recent_30d_review", str(args.patient_review_html), "preferred execution recent trade k-line review"),
        ("patient1c_recent_30d_daily_pnl", str(args.patient_daily_pnl), "preferred execution recent daily PnL chart"),
        ("original_recent_30d_review", str(args.original_review_html), "research baseline recent trade k-line review"),
        ("original_recent_30d_daily_pnl", str(args.original_daily_pnl), "research baseline recent daily PnL chart"),
        ("extended_time_regime_diagnostics_summary", str(args.extended_diagnostics_summary), "extended-time tier/fill/PnL diagnostics"),
        ("extended_time_regime_diagnostics_report", str(args.extended_diagnostics_report), "human-readable extended-time diagnostics"),
        ("low_tier_zero_defense_summary", str(args.low_zero_summary), "defensive low-tier zero position replay"),
        ("low_tier_zero_defense_report", str(args.low_zero_report), "human-readable low-tier zero defense check"),
        ("low_tier_zero_limit_placement_summary", str(args.low_zero_placement_summary), "defensive low-tier zero execution stress"),
        ("low_tier_zero_limit_placement_report", str(args.low_zero_placement_report), "human-readable defensive execution stress"),
        ("low_tier_scale_calibration_summary_json", str(args.low_scale_calibration_summary_json), "low-tier sizing calibration summary"),
        ("low_tier_scale_calibration_summary_csv", str(args.low_scale_calibration_summary_csv), "low-tier sizing calibration table"),
        ("low_tier_scale_calibration_report", str(args.low_scale_calibration_report), "human-readable low-tier scale calibration"),
        ("low02_patient1c_recent_30d_review", str(args.low02_review_html), "low=0.02 paper-candidate recent trade k-line review"),
        ("low02_patient1c_recent_30d_review_summary", str(args.low02_review_csv), "low=0.02 paper-candidate recent trade table"),
        ("low02_patient1c_recent_30d_daily_pnl", str(args.low02_daily_pnl), "low=0.02 paper-candidate recent daily PnL chart"),
        ("low02_patient1c_recent_30d_daily_pnl_summary", str(args.low02_daily_pnl_csv), "low=0.02 paper-candidate recent daily PnL table"),
        ("open_path_sizing_gate_summary_json", str(args.open_path_gate_summary_json), "causal extended/open path sizing-gate summary"),
        ("open_path_sizing_gate_summary_csv", str(args.open_path_gate_summary_csv), "causal extended/open path sizing-gate table"),
        ("open_path_sizing_gate_report", str(args.open_path_gate_report), "human-readable extended/open path sizing-gate report"),
        ("uvxy_pre60_closepos_gate_recent_30d_review", str(args.open_path_gate_review_html), "UVXY pre60 sizing-gate recent trade k-line review"),
        ("uvxy_pre60_closepos_gate_recent_30d_review_summary", str(args.open_path_gate_review_csv), "UVXY pre60 sizing-gate recent trade table"),
        ("uvxy_pre60_closepos_gate_recent_30d_daily_pnl", str(args.open_path_gate_daily_pnl), "UVXY pre60 sizing-gate recent daily PnL chart"),
        ("uvxy_pre60_closepos_gate_recent_30d_daily_pnl_summary", str(args.open_path_gate_daily_pnl_csv), "UVXY pre60 sizing-gate recent daily PnL table"),
        ("open_path_gate_manufacturing_stress_summary_json", str(args.open_path_gate_stress_summary_json), "UVXY gate versus low02 manufacturing stress summary"),
        ("open_path_gate_manufacturing_stress_summary_csv", str(args.open_path_gate_stress_summary_csv), "UVXY gate versus low02 manufacturing stress table"),
        ("open_path_gate_manufacturing_stress_report", str(args.open_path_gate_stress_report), "human-readable UVXY gate manufacturing stress report"),
        ("open_path_gate_stability_summary", str(args.open_path_gate_stability_summary), "UVXY gate trade-level stability audit summary"),
        ("open_path_gate_stability_report", str(args.open_path_gate_stability_report), "human-readable UVXY gate stability audit"),
        ("open_path_gate_stability_rank_summary", str(args.open_path_gate_stability_rank_summary), "ranked stability audit for saved open-path gates"),
        ("open_path_gate_stability_rank_report", str(args.open_path_gate_stability_rank_report), "human-readable open-path gate stability ranking"),
        ("opening_context_sizing_gate_summary_json", str(args.opening_context_summary_json), "signal-time opening context sizing-gate scan summary"),
        ("opening_context_sizing_gate_summary_csv", str(args.opening_context_summary_csv), "signal-time opening context sizing-gate scan table"),
        ("opening_context_sizing_gate_report", str(args.opening_context_report), "human-readable opening context sizing-gate scan"),
        ("opening_context_manufacturing_stress_summary_json", str(args.opening_context_stress_summary_json), "opening context brake versus current UVXY gate stress summary"),
        ("opening_context_manufacturing_stress_summary_csv", str(args.opening_context_stress_summary_csv), "opening context brake versus current UVXY gate stress table"),
        ("opening_context_manufacturing_stress_report", str(args.opening_context_stress_report), "human-readable opening context manufacturing stress"),
        ("opening_context_stability_summary", str(args.opening_context_stability_summary), "opening context trade-level delta/stability audit"),
        ("opening_context_stability_report", str(args.opening_context_stability_report), "human-readable opening context stability audit"),
        ("opening_qqq_bar_summary_json", str(args.opening_qqq_bar_summary_json), "QQQ bar-return opening brake watchlist summary"),
        ("opening_qqq_bar_summary_csv", str(args.opening_qqq_bar_summary_csv), "QQQ bar-return opening brake watchlist table"),
        ("opening_qqq_bar_report", str(args.opening_qqq_bar_report), "human-readable QQQ bar-return opening brake scan"),
        ("opening_qqq_bar_stress_summary_json", str(args.opening_qqq_bar_stress_summary_json), "QQQ bar-return watchlist manufacturing stress summary"),
        ("opening_qqq_bar_stress_summary_csv", str(args.opening_qqq_bar_stress_summary_csv), "QQQ bar-return watchlist manufacturing stress table"),
        ("opening_qqq_bar_stress_report", str(args.opening_qqq_bar_stress_report), "human-readable QQQ bar-return watchlist stress"),
        ("opening_qqq_bar_stability_summary", str(args.opening_qqq_bar_stability_summary), "QQQ bar-return watchlist trade-level stability audit"),
        ("opening_qqq_bar_stability_report", str(args.opening_qqq_bar_stability_report), "human-readable QQQ bar-return watchlist stability audit"),
        ("opening_qqq_bar_recent_30d_review", str(args.opening_qqq_bar_review_html), "QQQ bar-return watchlist recent trade k-line review"),
        ("opening_qqq_bar_recent_30d_review_summary", str(args.opening_qqq_bar_review_csv), "QQQ bar-return watchlist recent trade table"),
        ("opening_qqq_bar_recent_30d_daily_pnl", str(args.opening_qqq_bar_daily_pnl), "QQQ bar-return watchlist recent daily PnL chart"),
        ("opening_qqq_bar_recent_30d_daily_pnl_summary", str(args.opening_qqq_bar_daily_pnl_csv), "QQQ bar-return watchlist recent daily PnL table"),
        ("opening_regime_summary_json", str(args.opening_regime_summary_json), "low-degree opening regime consistency scan summary"),
        ("opening_regime_summary_csv", str(args.opening_regime_summary_csv), "low-degree opening regime consistency scan table"),
        ("opening_regime_report", str(args.opening_regime_report), "human-readable low-degree opening regime scan"),
        ("opening_regime_stress_summary_json", str(args.opening_regime_stress_summary_json), "best low-degree opening regime stress summary"),
        ("opening_regime_stress_summary_csv", str(args.opening_regime_stress_summary_csv), "best low-degree opening regime stress table"),
        ("opening_regime_stress_report", str(args.opening_regime_stress_report), "human-readable low-degree opening regime stress"),
        ("opening_regime_stability_summary", str(args.opening_regime_stability_summary), "best low-degree opening regime stability audit"),
        ("opening_regime_stability_report", str(args.opening_regime_stability_report), "human-readable low-degree opening regime stability audit"),
        ("paper_logger", str(args.paper_logger), "paper/live fill logging"),
        ("live_audit", str(args.live_audit), "live fill audit state"),
        ("decision_report", str(args.decision_report), "human decision record"),
    ]
    for symbol, row in spec["data"]["symbols"].items():
        rows.append((f"{symbol.lower()}_patched_csv", row["output_path"], "research-only patched bars"))
    return [{"artifact": name, "path": path, "role": role} for name, path, role in rows]


def write_runbook(path: Path, spec: dict[str, Any], gates: list[dict[str, Any]]) -> None:
    lines = [
        "# TQQQ Low-DD Patient1c Paper Runbook",
        "",
        "## Current Decision",
        "",
        f"- strategy: `{spec['strategy_id']}`",
        f"- status: `{spec['deployment_status']}`",
        f"- research baseline execution: `{spec['execution']['research_baseline_policy']}`",
        f"- preferred paper execution: `{spec['execution']['preferred_paper_policy']}`",
        "- this is paper-ready, not production-ready, until live touched-vs-filled gates pass",
        "",
        "## Trading Rule",
        "",
        "- Use the low-DD extended-time blend sizing score.",
        "- Enter with limit-only orders.",
        "- In paper execution mode, move the selected limit 1 cent more patient: long orders 1c lower, short orders 1c higher.",
        "- Keep original limit as the research baseline for comparison.",
        "- Test `low=0.02` as the next paper sizing candidate; keep `low=0.10` as the documented baseline and `low=0` as a defensive override.",
        "- For `low=0.02`, log intended quantity and submitted quantity because tiny low-tier orders can be changed by share rounding.",
        "- Test the UVXY pre60 close-position gate as the next sizing-brake candidate: if the feature is below its expanding past-order 35% quantile, downscale the order to 0.02.",
        "- Do not promote the UVXY gate from research to production until paper/live logs confirm intended quantity, submitted quantity, touched status, and fill behavior.",
        "- Keep opening-context brakes in research/watchlist only for now. `x_tqqq_minus_3qqq_prev_5` lowers DD but reduces validation PnL; `qqq_bar_move_pct_le_pastq0.80_failto0.02` improves the 2c hard case but loses the easier 1c case and is trade-concentrated.",
        "- Do not add a low-degree opening regime layer yet; the best tested combination (`rth_no_squeeze_or_high_2of3_failto0.02`) improved recent PnL but reduced validation PnL across the primary stress cases.",
        "",
        "## Gates",
        "",
        "| gate | status | observed | expected | notes |",
        "|---|---|---:|---|---|",
    ]
    for row in gates:
        lines.append(f"| `{row['gate']}` | {row['status']} | {row['observed']} | {row['expected']} | {row['notes']} |")
    lines.extend(
        [
            "",
            "## Next Required Evidence",
            "",
            "- Fill the live import template after paper/broker orders.",
            "- Record touched/not touched, filled quantity, average fill, first fill time, and cancel reason.",
            "- Refresh the live audit after at least 20 live orders and 5 touched orders.",
            "- Keep the fixedseed catalog pinned unless intentionally starting a new retraining branch.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def placement_row(frame: pd.DataFrame, policy: str, fill: float, exit_adv: float) -> dict[str, Any]:
    return one_row(
        frame[
            (frame["policy"] == policy)
            & (frame["fill_through_cents"] == fill)
            & (frame["exit_adverse_cents"] == exit_adv)
        ],
        f"{policy}|fill{fill}|exit{exit_adv}",
    )


def one_row(frame: pd.DataFrame, label: str) -> dict[str, Any]:
    if len(frame) != 1:
        raise ValueError(f"Expected exactly one row for {label}, found {len(frame)}")
    return frame.iloc[0].to_dict()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def max_session_date(path: Path) -> str:
    if not path.exists():
        return ""
    frame = pd.read_csv(path, usecols=["session_date"])
    if frame.empty:
        return ""
    return str(frame["session_date"].astype(str).max())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{datetime.now(UTC).timestamp():.0f}.tmp")
    tmp.write_text(json.dumps(to_native(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{datetime.now(UTC).timestamp():.0f}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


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
