from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

LOW_DIR = ROOT_DIR / "data/research/tqqq_low_tier_micro_scale_polygon_refresh_20260627_v3"
SESSION_DIR = ROOT_DIR / "data/research/tqqq_extended_session_klines_polygon_refresh_20260627_v1"
FEATURE_DIR = ROOT_DIR / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
QUEUE_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low005_hybrid_queue_sensitivity_polygon_refresh_20260627_v1"
LIMIT_BREAKPOINT_DIR = (
    ROOT_DIR / "data/research/tqqq_uvxy_pre60_low005_hybrid_limit_policy_queue_breakpoint_polygon_refresh_20260627_v1"
)
FRAGILITY_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low005_hybrid_fragility_audit_v1"
ECONOMIC_SAMPLE_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low_scale_economic_sample_audit_v1"
DECISION_DIR = ROOT_DIR / "data/research/tqqq_polygon_refresh_extended_iteration_20260627_v1"

DEFAULT_PROBE = ROOT_DIR / "data/research/tqqq_paper_logger_polygon_refresh_low005_20260627_v1/paper_order_probe.csv"
DEFAULT_LIVE_AUDIT_DIR = ROOT_DIR / "data/research/tqqq_live_fill_audit_polygon_refresh_low005_20260627_v1"
DEFAULT_PACKAGE_DIR = (
    ROOT_DIR / "data/research/tqqq_uvxy_pre60_low005_hybrid_strategy_package_polygon_refresh_20260627_v1"
)
DEFAULT_REFRESH_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low005_hybrid_strategy_refresh_polygon_v1"
DEFAULT_WORKSHEET_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low005_hybrid_execution_worksheet_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Refresh the current TQQQ UVXY-pre60 low=0.005 hybrid paper strategy state. "
            "This audits live fills and rebuilds the package; it does not retrain or reselect orders."
        )
    )
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    parser.add_argument("--live-audit-dir", type=Path, default=DEFAULT_LIVE_AUDIT_DIR)
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE_DIR)
    parser.add_argument("--refresh-dir", type=Path, default=DEFAULT_REFRESH_DIR)
    parser.add_argument("--worksheet-dir", type=Path, default=DEFAULT_WORKSHEET_DIR)
    parser.add_argument("--primary-policy", default="scale_full_limit_low_patient_1c")
    parser.add_argument("--defense-policy", default="original_patient_1c")
    parser.add_argument("--min-live-orders", type=int, default=20)
    parser.add_argument("--min-live-touched", type=int, default=5)
    parser.add_argument("--queue-miss-margin", type=float, default=0.05)
    parser.add_argument("--adverse-cents-warning", type=float, default=1.0)
    args = parser.parse_args(argv)

    args.refresh_dir.mkdir(parents=True, exist_ok=True)
    live_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts/analyze_tqqq_live_fill_logger.py"),
        "--probe",
        str(args.probe),
        "--out-dir",
        str(args.live_audit_dir),
        "--primary-policy",
        args.primary_policy,
        "--defense-policy",
        args.defense_policy,
        "--min-live-orders",
        str(args.min_live_orders),
        "--min-live-touched",
        str(args.min_live_touched),
        "--queue-miss-margin",
        str(args.queue_miss_margin),
        "--adverse-cents-warning",
        str(args.adverse_cents_warning),
    ]
    package_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts/build_tqqq_uvxy_pre60_low001_hybrid_package.py"),
        "--out-dir",
        str(args.package_dir),
        "--low-summary-csv",
        str(LOW_DIR / "low_tier_scale_calibration_summary.csv"),
        "--low-summary-json",
        str(LOW_DIR / "low_tier_scale_calibration_summary.json"),
        "--orders",
        str(LOW_DIR / "low_scale_0p005_orders.csv"),
        "--trades",
        str(LOW_DIR / "low_scale_0p005_scale_full_limit_low_patient_1c_fill2c_exitadv3c_trades.csv"),
        "--review-html",
        str(LOW_DIR / "low_scale_0p005_scale_full_limit_low_patient_1c_fill2c_exitadv3c_recent_30d_trade_review.html"),
        "--review-csv",
        str(LOW_DIR / "low_scale_0p005_scale_full_limit_low_patient_1c_fill2c_exitadv3c_recent_30d_trade_review.csv"),
        "--daily-pnl-svg",
        str(LOW_DIR / "low_scale_0p005_scale_full_limit_low_patient_1c_fill2c_exitadv3c_recent_30d_daily_pnl.svg"),
        "--daily-pnl-csv",
        str(LOW_DIR / "low_scale_0p005_scale_full_limit_low_patient_1c_fill2c_exitadv3c_recent_30d_daily_pnl.csv"),
        "--paper-logger",
        str(args.probe.with_name("paper_logger_summary.json")),
        "--paper-probe",
        str(args.probe),
        "--live-audit",
        str(args.live_audit_dir / "live_fill_audit_summary.json"),
        "--session-summary",
        str(SESSION_DIR / "extended_session_klines_summary.json"),
        "--feature-summary",
        str(FEATURE_DIR / "extended_path_feature_summary.json"),
        "--extended-findings",
        str(SESSION_DIR / "extended_time_kline_findings.md"),
        "--extended-review-html",
        str(SESSION_DIR / "recent_30d_extended_session_review.html"),
        "--decision-report",
        str(DECISION_DIR / "tqqq_low_tier_micro_scale_decision.md"),
        "--limit-decision",
        str(LIMIT_BREAKPOINT_DIR / "limit_policy_queue_breakpoint_decision.md"),
        "--queue-sensitivity-summary",
        str(QUEUE_DIR / "queue_sensitivity_summary.json"),
        "--queue-sensitivity-report",
        str(QUEUE_DIR / "queue_sensitivity_report.md"),
        "--limit-policy-breakpoint-summary",
        str(LIMIT_BREAKPOINT_DIR / "limit_placement_summary.json"),
        "--limit-policy-breakpoint-report",
        str(LIMIT_BREAKPOINT_DIR / "limit_placement_report.md"),
        "--limit-policy-breakpoint-decision",
        str(LIMIT_BREAKPOINT_DIR / "limit_policy_queue_breakpoint_decision.md"),
        "--fragility-audit-summary",
        str(FRAGILITY_DIR / "fragility_audit_summary.json"),
        "--fragility-audit-report",
        str(FRAGILITY_DIR / "fragility_audit_report.md"),
        "--economic-sample-audit-summary",
        str(ECONOMIC_SAMPLE_DIR / "economic_sample_audit_summary.json"),
        "--economic-sample-audit-report",
        str(ECONOMIC_SAMPLE_DIR / "economic_sample_audit_report.md"),
        "--low-scale",
        "0.005",
        "--strategy-id",
        "tqqq_uvxy_pre60_low005_hybrid_v1",
        "--policy",
        args.primary_policy,
        "--fill-through-cents",
        "2",
        "--exit-adverse-cents",
        "3",
    ]

    live_result = run_step(live_cmd)
    fragility_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts/audit_tqqq_low005_fragility.py"),
        "--trades",
        str(LOW_DIR / "low_scale_0p005_scale_full_limit_low_patient_1c_fill2c_exitadv3c_trades.csv"),
        "--queue-summary",
        str(QUEUE_DIR / "queue_sensitivity_summary.json"),
        "--out-dir",
        str(FRAGILITY_DIR),
    ]
    fragility_result = run_step(fragility_cmd)
    economic_sample_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts/audit_tqqq_low_scale_economic_sample.py"),
        "--low-dir",
        str(LOW_DIR),
        "--queue-summary",
        str(QUEUE_DIR / "queue_sensitivity_summary.json"),
        "--out-dir",
        str(ECONOMIC_SAMPLE_DIR),
    ]
    economic_sample_result = run_step(economic_sample_cmd)
    package_result = run_step(package_cmd)
    worksheet_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts/build_tqqq_low005_execution_worksheet.py"),
        "--probe",
        str(args.probe),
        "--out-dir",
        str(args.worksheet_dir),
        "--policy",
        args.primary_policy,
    ]
    worksheet_result = run_step(worksheet_cmd)

    live_summary_path = args.live_audit_dir / "live_fill_audit_summary.json"
    package_summary_path = args.package_dir / "strategy_package_summary.json"
    worksheet_summary_path = args.worksheet_dir / "execution_worksheet_summary.json"
    fragility_summary_path = FRAGILITY_DIR / "fragility_audit_summary.json"
    economic_sample_summary_path = ECONOMIC_SAMPLE_DIR / "economic_sample_audit_summary.json"
    gates_path = args.package_dir / "deployment_gates.csv"
    live_summary = read_json(live_summary_path)
    package_summary = read_json(package_summary_path)
    worksheet_summary = read_json(worksheet_summary_path)
    fragility_summary = read_json(fragility_summary_path)
    economic_sample_summary = read_json(economic_sample_summary_path)
    gates = pd.read_csv(gates_path, keep_default_na=False).to_dict("records")

    refresh = {
        "generated_at": datetime.now(UTC).isoformat(),
        "strategy_id": package_summary.get("strategy_id"),
        "deployment_status": package_summary.get("deployment_status"),
        "probe": str(args.probe),
        "live_audit_dir": str(args.live_audit_dir),
        "package_dir": str(args.package_dir),
        "worksheet_dir": str(args.worksheet_dir),
        "primary_policy": args.primary_policy,
        "live_decision": live_summary.get("decision", {}),
        "worksheet": {
            "rows": worksheet_summary.get("rows"),
            "recent_rows": worksheet_summary.get("recent_rows"),
            "live_rows": worksheet_summary.get("live_rows"),
            "touch_rate": worksheet_summary.get("historical_proxy", {}).get("touch_rate"),
            "through_1c_rate": worksheet_summary.get("historical_proxy", {}).get("through_1c_rate"),
            "queue_ambiguity_given_touch": worksheet_summary.get("historical_proxy", {}).get(
                "queue_ambiguity_given_touch"
            ),
        },
        "fragility": {
            "trade_bootstrap_full_pass_probability": fragility_summary.get("bootstrap", {})
            .get("trade_resample", {})
            .get("prob_full_pass"),
            "day_bootstrap_full_pass_probability": fragility_summary.get("bootstrap", {})
            .get("day_resample", {})
            .get("prob_full_pass"),
            "leave_one_day_failures": fragility_summary.get("concentration", {}).get("leave_one_day_failures"),
            "top_1_day_pct_of_total": fragility_summary.get("concentration", {}).get("top_1_day_pct_of_total"),
        },
        "economic_sample": {
            "raw_primary_gate_pass": economic_sample_summary.get("current_low005", {}).get("raw_primary_gate_pass"),
            "economic_primary_gate_pass": economic_sample_summary.get("current_low005", {}).get(
                "economic_primary_gate_pass"
            ),
            "raw_validation_trades": economic_sample_summary.get("current_low005", {}).get("raw_trades"),
            "full_tier_validation_trades": economic_sample_summary.get("current_low005", {}).get(
                "full_tier_trades"
            ),
            "min_effective_trades": economic_sample_summary.get("current_low005", {}).get(
                "shares_effective_trades"
            ),
            "low_tier_notional_share": economic_sample_summary.get("current_low005", {}).get(
                "low_tier_pct_of_notional"
            ),
        },
        "deployment_gates": gates,
        "commands": {
            "live_fill_audit": live_result,
            "fragility_audit": fragility_result,
            "economic_sample_audit": economic_sample_result,
            "strategy_package": package_result,
            "execution_worksheet": worksheet_result,
        },
        "outputs": {
            "live_fill_audit_report": str(args.live_audit_dir / "live_fill_audit_report.md"),
            "strategy_spec": str(args.package_dir / "strategy_spec.json"),
            "paper_trading_runbook": str(args.package_dir / "paper_trading_runbook.md"),
            "current_strategy_brief": str(args.package_dir / "current_strategy_brief.md"),
            "deployment_gates": str(gates_path),
            "execution_worksheet": str(args.worksheet_dir / "active_execution_worksheet.csv"),
            "recent_execution_worksheet": str(args.worksheet_dir / "recent_execution_worksheet.csv"),
            "execution_worksheet_report": str(args.worksheet_dir / "execution_worksheet_report.md"),
            "fragility_audit_report": str(FRAGILITY_DIR / "fragility_audit_report.md"),
            "economic_sample_audit_report": str(ECONOMIC_SAMPLE_DIR / "economic_sample_audit_report.md"),
            "refresh_report": str(args.refresh_dir / "refresh_report.md"),
            "refresh_summary": str(args.refresh_dir / "refresh_summary.json"),
        },
    }
    summary_path = args.refresh_dir / "refresh_summary.json"
    report_path = args.refresh_dir / "refresh_report.md"
    summary_path.write_text(json.dumps(to_native(refresh), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, refresh)
    print(json.dumps(to_native(refresh), indent=2, sort_keys=True))
    return 0


def run_step(command: list[str]) -> dict[str, Any]:
    result = subprocess.run(command, cwd=ROOT_DIR, check=False, capture_output=True, text=True)
    output = {
        "cmd": command,
        "returncode": result.returncode,
        "stdout_tail": tail_text(result.stdout),
        "stderr_tail": tail_text(result.stderr),
    }
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(command)}\n{result.stderr}")
    return output


def write_report(path: Path, refresh: dict[str, Any]) -> None:
    live = refresh["live_decision"]
    gates = refresh["deployment_gates"]
    fragility = refresh.get("fragility", {})
    economic = refresh.get("economic_sample", {})
    pass_count = sum(1 for row in gates if row.get("status") == "pass")
    pending_count = sum(1 for row in gates if row.get("status") != "pass")
    lines = [
        "# TQQQ UVXY Pre60 Low005 Hybrid Refresh Report",
        "",
        "## Status",
        "",
        f"- generated at: `{refresh['generated_at']}`",
        f"- strategy id: `{refresh['strategy_id']}`",
        f"- deployment status: `{refresh['deployment_status']}`",
        f"- primary policy: `{refresh['primary_policy']}`",
        f"- live action: `{live.get('action', '')}`",
        f"- live orders: {live.get('live_orders', 0)}",
        f"- live touched orders: {live.get('live_touched_orders', 0)}",
        f"- live queue miss rate: {float(live.get('live_queue_miss_rate', 0.0)):.1%}",
        f"- queue miss threshold: {float(live.get('queue_miss_warning_threshold', 0.0)):.1%}",
        f"- gates pass/pending: {pass_count} / {pending_count}",
        f"- execution worksheet rows: {refresh.get('worksheet', {}).get('rows', 0)}",
        f"- worksheet live rows: {refresh.get('worksheet', {}).get('live_rows', 0)}",
        f"- trade bootstrap full-pass probability: {float(fragility.get('trade_bootstrap_full_pass_probability') or 0.0):.1%}",
        f"- day bootstrap full-pass probability: {float(fragility.get('day_bootstrap_full_pass_probability') or 0.0):.1%}",
        f"- leave-one-day gate failures: {int(fragility.get('leave_one_day_failures') or 0)}",
        f"- raw validation trades / full-tier trades: {int(economic.get('raw_validation_trades') or 0)} / {int(economic.get('full_tier_validation_trades') or 0)}",
        f"- economic effective trades: {float(economic.get('min_effective_trades') or 0.0):.1f}",
        f"- economic primary gate: {bool(economic.get('economic_primary_gate_pass', False))}",
        "",
        "## Deployment Gates",
        "",
        "| gate | status | observed | expected |",
        "|---|---|---:|---|",
    ]
    for row in gates:
        lines.append(f"| `{row['gate']}` | {row['status']} | {row['observed']} | {row['expected']} |")
    lines.extend(
        [
            "",
            "## Read",
            "",
            "- This refresh does not retrain or reselect the strategy.",
            "- It re-reads the current paper order probe, audits live fills, and rebuilds the current strategy package.",
            "- It also reruns the fragility audit; net PnL can survive resampling better than the 60% win-rate gate.",
            "- It reruns the economic sample audit; raw trade count is not enough when most added trades are micro-sized.",
            "- If live order and touched-order gates are pending, keep collecting paper/live fill evidence.",
            "- If live queue miss exceeds the threshold after the sample gate, use the defense policy and cut low-tier size.",
            "",
            "## Files",
            "",
        ]
    )
    for label, file_path in refresh["outputs"].items():
        lines.append(f"- {label}: `{file_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def tail_text(text: str, limit: int = 4000) -> str:
    text = text.strip()
    return text[-limit:] if len(text) > limit else text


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
