#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
NY_TZ = ZoneInfo("America/New_York")


def main() -> int:
    parser = argparse.ArgumentParser(description="Write a local REAL refusal report before any broker call is made.")
    parser.add_argument("--kind", choices=("preflight", "health", "daily_launch"), required=True)
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--reason-code", required=True)
    parser.add_argument("--message", required=True)
    parser.add_argument("--expected-acc-id", default="0")
    parser.add_argument("--require-flat", action="store_true")
    args = parser.parse_args()

    report = build_report(
        kind=str(args.kind),
        session_date=str(args.session_date),
        out_dir=Path(args.out_dir),
        reason_code=str(args.reason_code),
        message=str(args.message),
        expected_acc_id=to_int(args.expected_acc_id),
        require_flat=bool(args.require_flat),
    )
    out_dir = Path(report["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = report_stem(str(args.kind), str(args.session_date))
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"report": str(json_path), "passed": False, "reason_code": args.reason_code}, indent=2))
    return 0


def report_stem(kind: str, session_date: str) -> str:
    if kind == "preflight":
        return f"real_preflight_check_{session_date}"
    if kind == "health":
        return f"futu_real_broker_health_check_{session_date}"
    if kind == "daily_launch":
        return f"real_daily_launch_refusal_{session_date}"
    raise ValueError(f"unsupported refusal report kind: {kind}")


def build_report(
    *,
    kind: str,
    session_date: str,
    out_dir: Path,
    reason_code: str,
    message: str,
    expected_acc_id: int = 0,
    require_flat: bool = False,
) -> dict[str, Any]:
    checks = {
        "launcher_refusal": {
            "pass": False,
            "detail": f"{reason_code}: {message}",
        }
    }
    summary = {
        "account": {
            "acc_id": int(expected_acc_id or 0),
            "security_firm": "",
        },
        "refused_before_broker_call": True,
    }
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "out_dir": str(out_dir),
        "expected_acc_id": int(expected_acc_id or 0),
        "passed": False,
        "refusal": {
            "kind": kind,
            "reason_code": reason_code,
            "message": message,
            "broker_calls_executed": False,
        },
        "summary": summary,
        "checks": checks,
    }
    if kind == "health":
        report["broker_prefix"] = "futu_real"
        report["require_flat"] = bool(require_flat)
    if kind == "daily_launch":
        report["mode"] = "real"
    return report


def render_markdown(report: dict[str, Any]) -> str:
    refusal = report.get("refusal", {}) if isinstance(report.get("refusal"), dict) else {}
    lines = [
        "# TQQQ REAL Refusal Report",
        "",
        f"- generated_at_utc: `{report.get('generated_at_utc', '')}`",
        f"- session_date: `{report.get('session_date', '')}`",
        f"- kind: `{refusal.get('kind', '')}`",
        f"- passed: `{report.get('passed')}`",
        f"- reason_code: `{refusal.get('reason_code', '')}`",
        f"- broker_calls_executed: `{refusal.get('broker_calls_executed')}`",
        f"- message: {refusal.get('message', '')}",
        "",
        "## Checks",
        "",
    ]
    checks = report.get("checks", {}) if isinstance(report.get("checks"), dict) else {}
    for name, payload in checks.items():
        if not isinstance(payload, dict):
            continue
        mark = "PASS" if payload.get("pass") else "FAIL"
        lines.append(f"- {mark} `{name}`: {payload.get('detail', '')}")
    return "\n".join(lines) + "\n"


def to_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
