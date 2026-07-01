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
DEFAULT_PROBE = ROOT_DIR / "data/research/tqqq_extended_path_blend_lowdd_paper_logger_v1/paper_order_probe.csv"
DEFAULT_LIVE_AUDIT_DIR = ROOT_DIR / "data/research/tqqq_extended_path_blend_lowdd_live_fill_audit_v1"
DEFAULT_PACKAGE_DIR = ROOT_DIR / "data/research/tqqq_lowdd_patient1c_strategy_package_v2"
DEFAULT_REFRESH_DIR = ROOT_DIR / "data/research/tqqq_lowdd_patient1c_strategy_refresh_v1"
DEFAULT_RISK_CONTROL_DIR = ROOT_DIR / "data/research/tqqq_lowdd_patient1c_risk_control_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refresh the TQQQ strategy state after paper/live fill logs are updated."
    )
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    parser.add_argument("--live-audit-dir", type=Path, default=DEFAULT_LIVE_AUDIT_DIR)
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE_DIR)
    parser.add_argument("--refresh-dir", type=Path, default=DEFAULT_REFRESH_DIR)
    parser.add_argument("--primary-policy", default="original_patient_1c")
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
        str(ROOT_DIR / "scripts/build_tqqq_lowdd_patient1c_package.py"),
        "--out-dir",
        str(args.package_dir),
        "--live-audit",
        str(args.live_audit_dir / "live_fill_audit_summary.json"),
    ]
    risk_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts/build_tqqq_risk_control_card.py"),
        "--live-audit",
        str(args.live_audit_dir / "live_fill_policy_audit.csv"),
        "--deployment-gates",
        str(args.package_dir / "deployment_gates.csv"),
        "--out-dir",
        str(DEFAULT_RISK_CONTROL_DIR),
    ]

    live_result = run_step(live_cmd)
    package_result = run_step(package_cmd)
    risk_result = run_step(risk_cmd)

    live_summary_path = args.live_audit_dir / "live_fill_audit_summary.json"
    package_summary_path = args.package_dir / "strategy_package_summary.json"
    gates_path = args.package_dir / "deployment_gates.csv"
    live_summary = read_json(live_summary_path)
    package_summary = read_json(package_summary_path)
    gates = pd.read_csv(gates_path).to_dict("records")

    refresh = {
        "generated_at": datetime.now(UTC).isoformat(),
        "probe": str(args.probe),
        "live_audit_dir": str(args.live_audit_dir),
        "package_dir": str(args.package_dir),
        "deployment_status": package_summary.get("deployment_status", package_summary.get("status")),
        "strategy_id": package_summary.get("strategy_id"),
        "live_decision": live_summary.get("decision", {}),
        "live_policy_audit": live_summary.get("live_policy_audit", []),
        "deployment_gates": gates,
        "commands": {
            "live_fill_audit": live_result,
            "risk_control": risk_result,
            "strategy_package": package_result,
        },
        "outputs": {
            "live_fill_audit_report": str(args.live_audit_dir / "live_fill_audit_report.md"),
            "risk_control_card": str(DEFAULT_RISK_CONTROL_DIR / "risk_control_card.md"),
            "strategy_spec": str(args.package_dir / "strategy_spec.json"),
            "paper_trading_runbook": str(args.package_dir / "paper_trading_runbook.md"),
            "deployment_gates": str(gates_path),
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
    result = subprocess.run(
        command,
        cwd=ROOT_DIR,
        check=False,
        capture_output=True,
        text=True,
    )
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
    gate_counts = {
        "pass": sum(1 for row in gates if row.get("status") == "pass"),
        "pending": sum(1 for row in gates if row.get("status") == "pending"),
    }
    lines = [
        "# TQQQ Strategy Refresh Report",
        "",
        "## Status",
        "",
        f"- generated at: `{refresh['generated_at']}`",
        f"- strategy id: `{refresh['strategy_id']}`",
        f"- deployment status: `{refresh['deployment_status']}`",
        f"- live action: `{live.get('action', '')}`",
        f"- live orders: {live.get('live_orders', 0)}",
        f"- live touched orders: {live.get('live_touched_orders', 0)}",
        f"- live queue miss rate: {float(live.get('live_queue_miss_rate', 0.0)):.1%}",
        f"- queue miss threshold: {float(live.get('queue_miss_warning_threshold', 0.0)):.1%}",
        f"- gates pass/pending: {gate_counts['pass']} / {gate_counts['pending']}",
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
            "- This refresh does not retrain or reselect a strategy.",
            "- It re-reads the paper order probe, audits live/paper fills, rebuilds the risk-control card and strategy package, and restates the gates.",
            "- If live order and touched-order gates are pending, keep using paper mode and collect fills.",
            "- If live queue miss exceeds threshold after the sample is large enough, switch to the patient defense or reduce size.",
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
